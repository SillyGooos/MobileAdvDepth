#!/usr/bin/env python3
"""Replay aligned depth and odometry through navigation without moving a robot.

The input is an NPZ capture from the recorder with reference_depth_m or
predicted_depth_m. Output is a JSONL decision trace in the recorded odom frame.
Arbitrary decisions must go through the `develop` branch first — no ad-hoc
changes directly to `main`/master without a development PR.
"""

from math import cos, sin
from pathlib import Path

import numpy as np

from shared_cli_helpers import base_parser, load, uses_square_gazebo_camera

from common.execution_runtime_helpers import write_jsonl
from common.shared_data_contracts import Observation, Pose
from nav.per_sector_range_extractor import extract_ranges
from nav.perception_defense_planning_pipeline import KNOWN_DEFENSES, Pipeline
from nav.reactive_planner import wrap_angle


def main() -> int:
    """Validate capture dimensions and generate reproducible policy commands."""
    parser = base_parser("Replay a recorded episode open loop")
    parser.add_argument("--in", dest="capture", type=Path, required=True)
    parser.add_argument("--goal", nargs=2, type=float, required=True, metavar=("X", "Y"))
    parser.add_argument("--defenses", nargs="*", choices=KNOWN_DEFENSES, default=[])
    parser.add_argument("--depth-key", choices=["reference_depth_m", "predicted_depth_m"],
                        default="reference_depth_m")
    parser.add_argument("--mask-floor", action="store_true",
                        help="apply the live evaluator's level-camera floor mask")
    args = parser.parse_args()
    if not np.all(np.isfinite(args.goal)):
        parser.error("goal coordinates must be finite")
    try:
        with np.load(args.capture, allow_pickle=False) as archive:
            poses = archive["odom_pose"]
            stamps = archive["timestamp_s"]
            depth_frames = archive[args.depth_key]
        config = load(args, gazebo_camera=uses_square_gazebo_camera(depth_frames.shape))
        intrinsics, sectors = config.robot.intrinsics(), config.sector_table
        if (depth_frames.ndim != 3 or depth_frames.shape[1:] != (intrinsics.height, intrinsics.width)
                or stamps.ndim != 1 or not len(stamps) or len(stamps) != len(depth_frames)
                or poses.shape != (len(stamps), 3) or not np.all(np.isfinite(poses))
                or not np.all(np.isfinite(stamps)) or np.any(np.diff(stamps) <= 0)):
            raise ValueError("capture arrays are empty, misaligned, or incompatible with camera configuration")
    except (KeyError, OSError, ValueError) as error:
        parser.error(str(error))

    pipeline = Pipeline(config, tuple(args.defenses))
    trace = []
    previous_pose = Pose(*poses[0])
    for stamp, pose_row, depth in zip(stamps, poses, depth_frames, strict=True):
        pose = Pose(*pose_row)
        yaw_delta = wrap_angle(pose.theta - previous_pose.theta)
        midpoint_heading = previous_pose.theta + yaw_delta / 2.0
        travel_m = ((pose.x - previous_pose.x) * cos(midpoint_heading)
                    + (pose.y - previous_pose.y) * sin(midpoint_heading))
        ranges, valid = extract_ranges(
            depth, intrinsics, sectors, max_range=config.robot.max_range,
            camera_height_m=config.robot.camera_height_m if args.mask_floor else None,
        )
        output = pipeline.step(
            Observation(ranges, valid, stamp=float(stamp)),
            pose, tuple(args.goal), travel_m, yaw_delta, depth=depth,
        )
        trace.append({
            "timestamp_s": float(stamp), "linear_m_s": output.command.v,
            "angular_rad_s": output.command.w, "stop": output.command.stop,
            "reason": output.command.reason, "flagged_sectors": int(np.count_nonzero(output.defense.flags)),
        })
        previous_pose = pose
    output_path = Path(args.out) if args.out else args.capture.with_suffix(".decisions.jsonl")
    write_jsonl(output_path, trace)
    print(f"wrote {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
