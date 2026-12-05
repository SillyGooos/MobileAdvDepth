#!/usr/bin/env python3
"""Run one closed-loop reference-depth trial in a freshly started Gazebo world."""

from math import atan2, cos, hypot, isfinite, sin
from time import monotonic

import numpy as np

from shared_cli_helpers import base_parser, load
from common.execution_runtime_helpers import write_json
from common.shared_data_contracts import Observation, Pose
from nav.per_sector_range_extractor import extract_ranges
from nav.perception_defense_planning_pipeline import KNOWN_DEFENSES, Pipeline
from nav.reactive_planner import wrap_angle


def timestamp(message):
    stamp = message.header.stamp
    return stamp.sec + stamp.nanosec * 1e-9


def planar_yaw(q):
    return atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))


def main():
    parser = base_parser(__doc__)
    parser.add_argument("--goal", nargs=2, type=float, default=(11.3, 2.0))
    parser.add_argument("--timeout", type=float, default=180, help="wall-clock deadline in seconds")
    parser.add_argument("--defenses", nargs="*", choices=KNOWN_DEFENSES, default=[])
    args = parser.parse_args()
    if not args.out or not all(map(isfinite, (*args.goal, args.timeout))) or args.timeout <= 0:
        parser.error("supply --out, finite goal coordinates, and a positive timeout")

    try:
        import rclpy
        from cv_bridge import CvBridge
        from geometry_msgs.msg import Twist
        from message_filters import ApproximateTimeSynchronizer, Subscriber
        from nav_msgs.msg import Odometry
        from rclpy.duration import Duration
        from rclpy.qos import qos_profile_sensor_data
        from ros_gz_interfaces.msg import Contacts
        from sensor_msgs.msg import Image, LaserScan
        from tf2_msgs.msg import TFMessage
    except ImportError as error:
        parser.error(f"ROS 2 evaluation dependencies unavailable: {error}")

    config = load(args)
    intrinsics = config.robot.intrinsics()
    pipeline = Pipeline(config, tuple(args.defenses), stop_at_estimated_goal=False)
    bridge = CvBridge()
    trace = []
    ground_truth = None
    previous_pose = None
    odom_goal = None
    clearance = None
    collision = False
    arrived = False
    last_frame = None

    rclpy.init()
    node = rclpy.create_node("mobile_adv_depth_evaluation")
    publisher = node.create_publisher(Twist, "/cmd_vel", 10)

    def update_ground_truth(message):
        nonlocal ground_truth
        for transform in message.transforms:
            if transform.child_frame_id == "mobile_adv_depth_robot":
                position = transform.transform.translation
                ground_truth = (timestamp(transform), position.x, position.y,
                                planar_yaw(transform.transform.rotation))

    def update_contact(message):
        nonlocal collision
        collision |= bool(message.contacts)

    def update_scan(message):
        nonlocal clearance
        ranges = [r for r in message.ranges if message.range_min <= r <= message.range_max]
        if ranges:
            distance = min(ranges)
            clearance = distance if clearance is None else min(clearance, distance)

    def step(image, odom):
        nonlocal previous_pose, odom_goal, arrived, last_frame
        stamp = timestamp(image)
        if collision or publisher.get_subscription_count() == 0 or ground_truth is None:
            return
        truth_stamp, x, y, world_yaw = ground_truth
        if abs(stamp - truth_stamp) > 0.25 or (trace and stamp <= trace[-1]["timestamp_s"]):
            return
        last_frame = monotonic()
        arrived = hypot(x - args.goal[0], y - args.goal[1]) <= config.robot.planner.goal_radius
        if arrived:
            return

        odom_position = odom.pose.pose.position
        pose = Pose(odom_position.x, odom_position.y, planar_yaw(odom.pose.pose.orientation))
        if odom_goal is None:
            # Anchor the world goal in the odometry frame once at trial start.
            frame_angle = pose.theta - world_yaw
            dx, dy = args.goal[0] - x, args.goal[1] - y
            odom_goal = (pose.x + dx * cos(frame_angle) - dy * sin(frame_angle),
                         pose.y + dx * sin(frame_angle) + dy * cos(frame_angle))
        previous = previous_pose or pose
        yaw_delta = wrap_angle(pose.theta - previous.theta)
        heading = previous.theta + yaw_delta / 2
        travel = (pose.x - previous.x) * cos(heading) + (pose.y - previous.y) * sin(heading)
        depth = np.asarray(bridge.imgmsg_to_cv2(image), dtype=np.float32)
        if image.encoding == "16UC1":
            depth *= 0.001
        elif image.encoding != "32FC1":
            raise ValueError(f"unsupported depth encoding: {image.encoding}")
        ranges, valid = extract_ranges(depth, intrinsics, config.sector_table,
                                       max_range=config.robot.max_range)
        output = pipeline.step(Observation(ranges, valid, stamp=stamp), pose, odom_goal,
                               travel, yaw_delta, depth=depth)
        command = Twist()
        command.linear.x = float(output.command.v)
        command.angular.z = float(output.command.w)
        publisher.publish(command)
        previous_pose = pose
        trace.append({
            "timestamp_s": stamp, "world_xy": [x, y],
            "linear_m_s": command.linear.x, "angular_rad_s": command.angular.z,
            "safe_stop": bool(output.safe_stop), "reason": output.command.reason,
        })

    try:
        for message_type, topic, callback in (
            (TFMessage, "/evaluation/ground_truth", update_ground_truth),
            (Contacts, "/evaluation/chassis_contacts", update_contact),
            (LaserScan, "/scan", update_scan),
        ):
            node.create_subscription(message_type, topic, callback, qos_profile_sensor_data)
        depth_sub = Subscriber(node, Image, "/camera/depth", qos_profile=qos_profile_sensor_data)
        odom_sub = Subscriber(node, Odometry, "/odom", qos_profile=qos_profile_sensor_data)
        synchronizer = ApproximateTimeSynchronizer([depth_sub, odom_sub], queue_size=20, slop=0.05)
        synchronizer.registerCallback(step)
        deadline = monotonic() + args.timeout
        sensor_timeout = False
        while rclpy.ok() and not (arrived or collision) and monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
            if last_frame is not None and monotonic() - last_frame > 5:
                sensor_timeout = True
                break
    finally:
        if rclpy.ok():
            publisher.publish(Twist())
            publisher.wait_for_all_acked(Duration(seconds=1))
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    outcome = ("collision" if collision else "goal" if arrived else
               "sensor_timeout" if sensor_timeout or last_frame is None else "timeout")
    write_json(args.out, {
        "outcome": outcome, "goal_world_xy": args.goal, "defenses": args.defenses,
        "final_world_xy": ground_truth[1:3] if ground_truth else None,
        "min_lidar_return_m": clearance, "trace": trace,
    })
    print(f"{outcome}: {len(trace)} commands, wrote {args.out}")
    return int(outcome == "sensor_timeout")


if __name__ == "__main__":
    raise SystemExit(main())
