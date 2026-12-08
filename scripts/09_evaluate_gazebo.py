#!/usr/bin/env python3
"""Run one closed-loop depth-navigation trial in a fresh Gazebo world.

Reference mode reads simulator depth. Predicted mode runs the configured
metric depth model on RGB. Both use synchronized wheel odometry for control
and independent simulator pose and contacts for scoring.
"""

from concurrent.futures import ThreadPoolExecutor
from math import atan2, cos, hypot, isfinite, sin
from time import monotonic, perf_counter

import numpy as np

from shared_cli_helpers import base_parser, load
from common.execution_runtime_helpers import resolve_device, write_json
from common.shared_data_contracts import Command, Observation, Pose
from nav.lidar_command_guard import guard_forward_motion
from nav.odometry_steering import track_avoidance_heading
from nav.per_sector_range_extractor import extract_ranges
from nav.perception_defense_planning_pipeline import KNOWN_DEFENSES, Pipeline
from nav.reactive_planner import wrap_angle


MAX_GUARD_SCAN_AGE_S = 0.25
STEERING_PERIOD_S = 0.05


def timestamp(message):
    stamp = message.header.stamp
    return stamp.sec + stamp.nanosec * 1e-9


def planar_yaw(q):
    return atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))


def main() -> int:
    """Run the selected depth source and write a per-command evaluation trace."""
    parser = base_parser(__doc__)
    parser.add_argument("--goal", nargs=2, type=float, default=(11.3, 2.0))
    parser.add_argument("--timeout", type=float, default=180, help="wall-clock deadline in seconds")
    parser.add_argument(
        "--depth-source", choices=("reference", "predicted"), default="reference",
        help="use simulator depth or run Depth Anything V2 on live RGB",
    )
    parser.add_argument(
        "--compare-reference", action="store_true",
        help="log aligned simulator depth as a diagnostic in predicted mode",
    )
    parser.add_argument("--diagnose-sector-ranges", action="store_true",
                        help="log usable pixel counts and ranges before the range limits")
    parser.add_argument("--odometry-steering", action="store_true",
                        help="track avoidance headings independently of RGB inference")
    parser.add_argument("--lidar-guard", action="store_true",
                        help="latch a full stop when the front laser scan detects an obstacle in the path")
    parser.add_argument("--include-floor", action="store_true", help="reproduce legacy range extraction without floor masking")
    parser.add_argument("--defenses", nargs="*", choices=KNOWN_DEFENSES, default=[])
    args = parser.parse_args()
    if args.compare_reference and args.depth_source != "predicted":
        parser.error("--compare-reference requires --depth-source predicted")
    if args.odometry_steering and (args.depth_source != "predicted" or args.lidar_guard):
        parser.error("--odometry-steering requires predicted depth and the LiDAR guard off")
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

    config = load(args, gazebo_camera=True)
    intrinsics = config.robot.intrinsics()
    pipeline = Pipeline(config, tuple(args.defenses), stop_at_estimated_goal=False)
    depth_model = None
    inference_device = None
    image_topic = "/camera/depth"
    if args.depth_source == "predicted":
        try:
            import torch
            from depth import DepthModel

            settings = config.depth
            inference_device = resolve_device(settings.device)
            if inference_device == "cpu":
                torch.set_num_threads(settings.num_threads)
            depth_model = DepthModel(
                settings.model_name, config.path(settings.checkpoint),
                settings.min_depth, settings.max_depth, encoder=settings.encoder,
                input_size=settings.input_size, device=inference_device,
            )
            image_topic = "/camera/image_raw"
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            parser.error(f"predicted depth setup failed: {error}")
    bridge = CvBridge()
    trace = []
    ground_truth = None
    previous_pose = None
    odom_goal = None
    clearance = None
    latest_scan = None
    latched_guard_command = None
    first_contact = None
    arrived = False
    last_frame = None
    latest_odom = None
    latest_guidance = None
    steering_trace = []
    inference_job = None
    worker = ThreadPoolExecutor(max_workers=1) if args.odometry_steering else None

    rclpy.init()
    node = rclpy.create_node("mobile_adv_depth_evaluation")
    publisher = node.create_publisher(Twist, "/cmd_vel", 10)

    def update_ground_truth(message):
        nonlocal ground_truth, arrived
        for transform in message.transforms:
            if transform.child_frame_id == "mobile_adv_depth_robot":
                position = transform.transform.translation
                ground_truth = (timestamp(transform), position.x, position.y,
                                planar_yaw(transform.transform.rotation))
                if worker is not None:
                    arrived = hypot(position.x - args.goal[0], position.y - args.goal[1]) <= config.robot.planner.goal_radius

    def update_contact(message):
        nonlocal first_contact
        if first_contact is None and message.contacts:
            contact = message.contacts[0]
            first_contact = {
                "timestamp_s": timestamp(message),
                "collision_names": [contact.collision1.name, contact.collision2.name],
            }

    def update_scan(message):
        nonlocal clearance, latest_scan
        latest_scan = message
        ranges = [r for r in message.ranges if message.range_min <= r <= message.range_max]
        if ranges:
            distance = min(ranges)
            clearance = distance if clearance is None else min(clearance, distance)

    def decode_reference_depth(image) -> np.ndarray:
        """Convert a simulator depth message to optical-axis metres."""
        depth_m = np.asarray(bridge.imgmsg_to_cv2(image), dtype=np.float32)
        if image.encoding == "16UC1":
            return depth_m * 0.001
        if image.encoding != "32FC1":
            raise ValueError(f"unsupported depth encoding: {image.encoding}")
        return depth_m

    def extract_sector_ranges(
        depth_m: np.ndarray, mask_floor: bool,
        diagnostics: dict[str, list[int | float | None]] | None = None,
        *, predicted: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply the evaluator intrinsics and optionally discard floor points."""
        return extract_ranges(
            depth_m, intrinsics, config.sector_table, max_range=config.robot.max_range,
            camera_height_m=config.robot.camera_height_m if mask_floor else None,
            diagnostics=diagnostics, cap_far_ranges=predicted,
        )

    def encode_ranges(ranges: np.ndarray, valid: np.ndarray) -> list[float | None]:
        """Serialize ranges in sector order, with null for unmeasured sectors."""
        return [float(value) if value_ok else None
                for value, value_ok in zip(ranges, valid, strict=True)]

    def update_odometry(message) -> None:
        """Retain the latest steering observation and its wall-clock arrival."""
        nonlocal latest_odom
        latest_odom = message, monotonic()

    def publish_velocity(request: Command):
        """Convert a planner command to ROS velocity and publish it."""
        command = Twist()
        command.linear.x = float(request.v)
        command.angular.z = float(request.w)
        publisher.publish(command)
        return command

    def publish_steering() -> None:
        """Track the latest camera-selected heading without waiting for inference."""
        if latest_guidance is None or latest_odom is None or arrived or first_contact is not None:
            publisher.publish(Twist())
            return
        request, capture_time = latest_guidance
        odom, received_at = latest_odom
        now = monotonic()
        yaw_rad = planar_yaw(odom.pose.pose.orientation)
        yaw_rate = float(odom.twist.twist.angular.z)
        command = track_avoidance_heading(
            request, config.robot.planner, yaw_rad, yaw_rate,
            now - capture_time, now - received_at,
        )
        publish_velocity(command)
        steering_trace.append({
            "odom_timestamp_s": timestamp(odom), "odom_yaw_rad": yaw_rad,
            "odom_angular_rad_s": yaw_rate, "angular_rad_s": command.w,
            "linear_m_s": command.v, "heading_target_rad": request.avoidance_heading_rad,
            "reason": command.reason,
        })

    def predict(image):
        """Run inference for one RGB image and return depth and elapsed milliseconds."""
        rgb = bridge.imgmsg_to_cv2(image, desired_encoding="rgb8")
        started_at = perf_counter()
        depth = depth_model.estimate(rgb)
        return depth, (perf_counter() - started_at) * 1000.0

    def accept_frame(image, odom, reference_image=None) -> None:
        """Accept a matched frame when inference is idle, without queuing old images."""
        nonlocal arrived, last_frame, inference_job
        stamp = timestamp(image)
        if (inference_job is not None or first_contact is not None or arrived
                or publisher.get_subscription_count() == 0 or ground_truth is None):
            return
        truth_stamp, x, y, world_yaw = ground_truth
        if abs(stamp - truth_stamp) > 0.25 or (trace and stamp <= trace[-1]["timestamp_s"]):
            return
        last_frame = monotonic()
        arrived = hypot(x - args.goal[0], y - args.goal[1]) <= config.robot.planner.goal_radius
        if arrived:
            return
        inputs = (stamp, odom, reference_image, x, y, world_yaw, perf_counter(), last_frame)
        if worker is not None:
            inference_job = worker.submit(predict, image), inputs
        else:
            result = predict(image) if depth_model is not None else (decode_reference_depth(image), None)
            step(*inputs, *result)

    def step(stamp, odom, reference_image, x, y, world_yaw, compute_start, capture_time,
             depth, inference_ms) -> None:
        """Update planning from a completed depth frame on the ROS executor thread."""
        nonlocal previous_pose, odom_goal, latched_guard_command, latest_guidance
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
        range_diagnostics = {} if args.diagnose_sector_ranges else None
        ranges, valid = extract_sector_ranges(
            depth, not args.include_floor, range_diagnostics, predicted=depth_model is not None,
        )
        output = pipeline.step(Observation(ranges, valid, stamp=stamp), pose, odom_goal,
                               travel, yaw_delta, depth=depth)
        requested_command = output.command
        guarded_command = requested_command
        if args.lidar_guard:
            if latched_guard_command is not None:
                guarded_command = latched_guard_command
            elif latest_scan is None or abs(timestamp(latest_scan) - stamp) > MAX_GUARD_SCAN_AGE_S:
                guarded_command = Command(v=0.0, w=0.0, reason="lidar_unavailable")
            else:
                guarded_command = guard_forward_motion(
                    requested_command, latest_scan.ranges, latest_scan.angle_min,
                    latest_scan.angle_increment, latest_scan.range_min, latest_scan.range_max,
                    corridor_half_width_m=config.robot.robot_radius,
                    stop_distance_m=config.robot.planner.d_hard_stop,
                )
                if guarded_command.reason == "lidar_guard":
                    latched_guard_command = guarded_command
        if worker is not None:
            latest_guidance = guarded_command, capture_time
            linear_speed, angular_speed = guarded_command.v, guarded_command.w
        else:
            published = publish_velocity(guarded_command)
            linear_speed, angular_speed = published.linear.x, published.angular.z
        previous_pose = pose
        row = {
            "timestamp_s": stamp, "world_xy": [x, y],
            "inference_ms": inference_ms,
            "command_compute_ms": (perf_counter() - compute_start) * 1000.0,
            "world_goal_distance_m": hypot(x - args.goal[0], y - args.goal[1]),
            "odom_goal_distance_m": hypot(pose.x - odom_goal[0], pose.y - odom_goal[1]),
            "range_by_sector_m": encode_ranges(ranges, valid),
            "linear_m_s": linear_speed, "angular_rad_s": angular_speed,
            "avoidance_heading_rad": requested_command.avoidance_heading_rad,
            "avoidance_turn_active": requested_command.avoidance_turn_active,
            "odom_timestamp_s": timestamp(odom),
            "odom_yaw_rad": pose.theta,
            "prediction_motion": {"travel_m": travel, "yaw_delta_rad": yaw_delta},
            "odom_angular_rad_s": float(odom.twist.twist.angular.z),
            "safe_stop": bool(output.safe_stop), "reason": guarded_command.reason,
            "flagged_sectors": np.flatnonzero(output.defense.flags).tolist(),
            "excluded_sectors": np.flatnonzero(output.defense.exclude).tolist(),
            "requested_linear_m_s": requested_command.v,
        }
        if range_diagnostics is not None:
            goal_bearing_rad = atan2(odom_goal[1] - pose.y, odom_goal[0] - pose.x)
            goal_ray_rad = -wrap_angle(goal_bearing_rad - pose.theta)
            bearings = config.sector_table.bearings
            goal_sector = (int(np.argmin(np.abs(bearings - goal_ray_rad)))
                           if bearings.min() <= goal_ray_rad <= bearings.max() else None)
            row["sector_diagnostics"] = {
                **range_diagnostics, "goal_sector": goal_sector,
                "max_range_m": config.robot.max_range,
            }
        if reference_image is not None:
            reference_depth = decode_reference_depth(reference_image)
            row["matched_depth"] = {
                "reference_timestamp_s": timestamp(reference_image),
                "reference_unmasked_m": encode_ranges(*extract_sector_ranges(reference_depth, False)),
                "reference_masked_m": encode_ranges(*extract_sector_ranges(reference_depth, True)),
                "predicted_unmasked_m": (
                    row["range_by_sector_m"] if args.include_floor
                    else encode_ranges(*extract_sector_ranges(depth, False, predicted=True))
                ),
                "predicted_masked_m": (
                    encode_ranges(*extract_sector_ranges(depth, True, predicted=True)) if args.include_floor
                    else row["range_by_sector_m"]
                ),
            }
        trace.append(row)

    try:
        for message_type, topic, callback in (
            (TFMessage, "/evaluation/ground_truth", update_ground_truth),
            (Contacts, "/evaluation/chassis_contacts", update_contact),
            (LaserScan, "/scan", update_scan),
        ):
            node.create_subscription(message_type, topic, callback, qos_profile_sensor_data)
        image_sub = Subscriber(node, Image, image_topic, qos_profile=qos_profile_sensor_data)
        odom_sub = Subscriber(node, Odometry, "/odom", qos_profile=qos_profile_sensor_data)
        subscribers = [image_sub, odom_sub]
        if args.compare_reference:
            subscribers.append(Subscriber(node, Image, "/camera/depth", qos_profile=qos_profile_sensor_data))
        synchronizer = ApproximateTimeSynchronizer(subscribers, queue_size=20, slop=0.05)
        synchronizer.registerCallback(accept_frame)
        if worker is not None:
            node.create_subscription(Odometry, "/odom", update_odometry, qos_profile_sensor_data)
            node.create_timer(STEERING_PERIOD_S, publish_steering)
        deadline = monotonic() + args.timeout
        sensor_timeout = False
        while rclpy.ok() and not (arrived or first_contact is not None) and monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
            if inference_job is not None and not (arrived or first_contact is not None):
                future, inputs = inference_job
                if future.done():
                    inference_job = None
                    step(*inputs, *future.result())
            if last_frame is not None and monotonic() - last_frame > 5:
                sensor_timeout = True
                break
    finally:
        if rclpy.ok():
            publisher.publish(Twist())
            publisher.wait_for_all_acked(Duration(seconds=1))
        if worker is not None:
            worker.shutdown(cancel_futures=True)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    outcome = ("collision" if first_contact is not None else "goal" if arrived else
               "sensor_timeout" if sensor_timeout or last_frame is None else "timeout")
    inference_times = [row["inference_ms"] for row in trace if row["inference_ms"] is not None]
    write_json(args.out, {
        "outcome": outcome, "goal_world_xy": args.goal, "defenses": args.defenses,
        "lidar_guard": args.lidar_guard,
        "odometry_steering": args.odometry_steering,
        "steering_trace": steering_trace,
        "floor_mask": not args.include_floor,
        "diagnose_sector_ranges": args.diagnose_sector_ranges,
        "first_contact": first_contact,
        "depth_source": args.depth_source,
        "cap_far_predicted_ranges": depth_model is not None,
        "compare_reference": args.compare_reference,
        "speed_cap_m_s": config.robot.planner.v_max,
        "avoid_entry_clearance_m": config.robot.planner.d_avoid,
        "avoid_goal_exit_clearance_m": config.robot.planner.avoid_goal_exit_clearance_m,
        "avoid_turn_speed_cap_m_s": config.robot.planner.avoid_turn_v_max,
        "inference_device": inference_device,
        "camera_width_px": intrinsics.width,
        "camera_height_px": intrinsics.height,
        "camera_hfov_deg": config.robot.camera.hfov_deg,
        "inference_resolution_setting_px": config.depth.input_size if depth_model is not None else None,
        "inference_ms": ({
            "frames": len(inference_times),
            "median": float(np.median(inference_times)),
            "p95": float(np.percentile(inference_times, 95)),
        } if inference_times else None),
        "final_world_xy": ground_truth[1:3] if ground_truth else None,
        "min_lidar_return_m": clearance, "trace": trace,
    })
    print(f"{outcome}: {len(trace)} commands, wrote {args.out}")
    return int(outcome == "sensor_timeout")


if __name__ == "__main__":
    raise SystemExit(main())
