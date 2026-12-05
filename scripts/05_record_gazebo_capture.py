#!/usr/bin/env python3
"""Record synchronized ROS 2 RGB, reference depth, and wheel odometry.

The corridor bridge supplies these topics. The resulting NumPy archive can be
read by the depth calibration and open-loop replay CLIs.
Arbitrary decisions must go through the `develop` branch first — no ad-hoc
changes directly to `main`/master without a development PR.
"""

import argparse
from math import atan2
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

import numpy as np


def write_capture(output: Path, frames: list[tuple]) -> None:
    """Atomically write synchronized timestamp, image, depth, and pose arrays."""
    timestamps, images, depths, poses = zip(*frames, strict=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, prefix=".capture-", delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            np.savez_compressed(
                temporary, timestamp_s=np.asarray(timestamps), rgb=np.stack(images),
                reference_depth_m=np.stack(depths), odom_pose=np.asarray(poses),
            )
            temporary.flush()
            temporary_path.replace(output)
        finally:
            temporary_path.unlink(missing_ok=True)


def main() -> int:
    """Collect a bounded set of aligned ROS frames or fail on timeout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--timeout", type=float, default=20.0)
    args = parser.parse_args()
    if args.frames <= 0 or not np.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("frames and timeout must be positive")

    try:
        import rclpy
        from cv_bridge import CvBridge
        from message_filters import ApproximateTimeSynchronizer, Subscriber
        from nav_msgs.msg import Odometry
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image
    except ImportError as error:
        parser.error(f"ROS 2 capture dependencies unavailable: {error}")

    frames: list[tuple] = []
    bridge = CvBridge()

    def collect_pair(image: Image, depth: Image, odom: Odometry) -> None:
        """Convert one synchronized tuple to RGB, metric depth, and planar pose."""
        stamp = image.header.stamp.sec + 1e-9 * image.header.stamp.nanosec
        if len(frames) >= args.frames or (frames and stamp <= frames[-1][0]):
            return
        rgb = bridge.imgmsg_to_cv2(image, desired_encoding="rgb8")
        if depth.encoding not in ("32FC1", "16UC1"):
            raise ValueError(f"unsupported depth encoding: {depth.encoding}")
        depth_m = np.asarray(bridge.imgmsg_to_cv2(depth), dtype=np.float32)
        if depth.encoding == "16UC1":
            depth_m *= 0.001
        if rgb.shape[:2] != depth_m.shape:
            raise ValueError("RGB and reference depth frames are not aligned")
        pose = odom.pose.pose
        orientation = pose.orientation
        yaw = atan2(
            2 * (orientation.w * orientation.z + orientation.x * orientation.y),
            1 - 2 * (orientation.y ** 2 + orientation.z ** 2),
        )
        frames.append((stamp, rgb.copy(), depth_m.copy(), (pose.position.x, pose.position.y, yaw)))

    rclpy.init()
    node = rclpy.create_node("mobile_adv_depth_capture")
    try:
        subscriptions = [
            Subscriber(node, msg_type, topic, qos_profile=qos_profile_sensor_data)
            for msg_type, topic in (
                (Image, "/camera/image_raw"), (Image, "/camera/depth"), (Odometry, "/odom"),
            )
        ]
        synchronizer = ApproximateTimeSynchronizer(subscriptions, queue_size=20, slop=0.05)
        synchronizer.registerCallback(collect_pair)
        deadline = monotonic() + args.timeout
        while len(frames) < args.frames and monotonic() < deadline and rclpy.ok():
            rclpy.spin_once(node, timeout_sec=min(0.25, max(0.0, deadline - monotonic())))
        if len(frames) < args.frames:
            parser.error(f"received {len(frames)} of {args.frames} requested synchronized frames")
        write_capture(args.out, frames)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
