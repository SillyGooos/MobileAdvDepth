#!/usr/bin/env python3
"""Compare checkpoint predictions on identical RGB-D frames at the stop threshold.

Prediction archives come from 03_calibrate_depth.py. Sector extraction uses
the same floor mask and configuration as the Gazebo evaluator.
"""

from pathlib import Path

import numpy as np

from shared_cli_helpers import base_parser, load, uses_square_gazebo_camera
from common.execution_runtime_helpers import write_json
from nav.per_sector_range_extractor import extract_ranges


def summarize_stop_zone(
    reference_m: np.ndarray, predicted_m: np.ndarray, threshold_m: float,
) -> dict:
    """Count frame-level stop signals and localize detection to the true sectors."""
    close_sectors = reference_m < threshold_m
    predicted_close = predicted_m < threshold_m
    close_frames = close_sectors.any(axis=1)
    predicted_stops = predicted_close.any(axis=1)
    paired = np.isfinite(reference_m) & np.isfinite(predicted_m)
    residual_m = predicted_m[paired] - reference_m[paired]
    return {
        "frames": len(reference_m),
        "reference_stop_frames": int(close_frames.sum()),
        "missed_stop_frames": int((close_frames & ~predicted_stops).sum()),
        "stops_outside_reference_zone": int((~close_frames & predicted_stops).sum()),
        "reference_close_sectors": int(close_sectors.sum()),
        "detected_close_sectors": int((close_sectors & predicted_close).sum()),
        "paired_sector_mae_m": float(np.mean(np.abs(residual_m))) if residual_m.size else None,
    }


def main() -> int:
    """Read two or more archives, verify pairing, and write stop-zone metrics."""
    parser = base_parser(__doc__)
    parser.add_argument("--archives", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    if len(args.archives) < 2 or not args.out:
        parser.error("supply at least two prediction archives and --out")
    if Path(args.out).resolve() in {path.resolve() for path in args.archives}:
        parser.error("--out must differ from the archives")

    def extract_frame_ranges(depth_frames_m: np.ndarray) -> np.ndarray:
        """Return floor-masked ranges for each depth frame and camera sector."""
        return np.stack([
            extract_ranges(
                depth_m, intrinsics, config.sector_table, max_range=config.robot.max_range,
                camera_height_m=config.robot.camera_height_m,
            )[0]
            for depth_m in depth_frames_m
        ])

    input_keys = ("timestamp_s", "rgb", "reference_depth_m")
    scores = []
    try:
        with np.load(args.archives[0], allow_pickle=False) as first:
            shared_inputs = {key: first[key] for key in input_keys}
        reference = shared_inputs["reference_depth_m"]
        config = load(args, gazebo_camera=uses_square_gazebo_camera(reference.shape))
        intrinsics = config.robot.intrinsics()
        threshold_m = config.robot.planner.d_hard_stop
        reference_ranges_m = extract_frame_ranges(reference)
        for archive_path in args.archives:
            with np.load(archive_path, allow_pickle=False) as archive:
                if any(
                    not np.array_equal(archive[key], shared_inputs[key], equal_nan=True)
                    for key in input_keys
                ):
                    parser.error(f"{archive_path} does not contain the same aligned frames")
                predicted = archive["predicted_depth_m"]
                if predicted.shape != reference.shape:
                    parser.error(f"{archive_path} has misaligned prediction dimensions")
            scores.append({
                "archive": str(archive_path),
                **summarize_stop_zone(
                    reference_ranges_m, extract_frame_ranges(predicted), threshold_m,
                ),
            })
    except (KeyError, OSError, ValueError) as error:
        parser.error(str(error))
    write_json(args.out, {"stop_threshold_m": threshold_m, "scores": scores})
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
