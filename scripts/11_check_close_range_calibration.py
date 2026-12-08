#!/usr/bin/env python3
"""Fit an additive sector-range correction and score held-out Gazebo traces.

Uses the same floor-masked extraction as the evaluator. The fit archive comes
from the depth calibration script. Tests use complete matched-depth traces
from other drives. All depths and sector ranges are in metres.
"""

import json
from pathlib import Path

import numpy as np

from shared_cli_helpers import base_parser, load, uses_square_gazebo_camera
from common.execution_runtime_helpers import write_json
from nav.per_sector_range_extractor import extract_ranges


def main() -> int:
    """Fit on a capture with predictions and write a JSON report for each trace."""
    parser = base_parser(__doc__)
    parser.add_argument("--fit-capture", type=Path, required=True)
    parser.add_argument("--held-out-traces", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    if not args.out:
        parser.error("--out is required")
    with np.load(args.fit_capture) as capture:
        shape = capture["reference_depth_m"].shape
        config = load(args, gazebo_camera=uses_square_gazebo_camera(shape))
        intrinsics = config.robot.intrinsics()
        threshold_m = config.robot.planner.d_hard_stop
        fit_reference, fit_prediction = (
            np.stack([
                extract_ranges(depth_m, intrinsics, config.sector_table,
                               max_range=config.robot.max_range,
                               camera_height_m=config.robot.camera_height_m)[0]
                for depth_m in capture[key]
            ])
            for key in ("reference_depth_m", "predicted_depth_m")
        )
    close_pairs = (fit_reference < threshold_m) & np.isfinite(fit_prediction)
    if not close_pairs.any():
        parser.error("the fit capture has no paired sectors inside the stop zone")
    offset_m = float(np.median((fit_prediction - fit_reference)[close_pairs]))
    offset_m = max(0.0, offset_m)

    results = []
    for path in args.held_out_traces:
        rows = json.loads(path.read_text())["trace"]
        if not rows or any("matched_depth" not in row for row in rows):
            parser.error(f"{path} must contain a nonempty matched-depth trace")
        reference_m, predicted_m = (
            np.array([row["matched_depth"][key] for row in rows], dtype=float)
            for key in ("reference_masked_m", "predicted_masked_m")
        )
        stop_frames = (reference_m < threshold_m).any(axis=1)
        close_pairs = (reference_m < threshold_m) & np.isfinite(predicted_m)
        residual_m = predicted_m - reference_m
        finite_residuals_m = residual_m[np.isfinite(residual_m)]
        if not finite_residuals_m.size:
            parser.error(f"{path} has no paired finite sectors")
        corrected_m = np.maximum(0.0, predicted_m - offset_m)
        raw_stops = (predicted_m < threshold_m).any(axis=1)
        corrected_stops = (corrected_m < threshold_m).any(axis=1)
        results.append({
            "trace": str(path),
            "stop_zone_frames": int(stop_frames.sum()),
            "close_sector_median_error_m": (
                float(np.median(residual_m[close_pairs])) if close_pairs.any() else None
            ),
            "raw_mae_m": float(np.mean(np.abs(finite_residuals_m))),
            "corrected_mae_m": float(np.nanmean(np.abs(corrected_m - reference_m))),
            "raw_stop_zone_hits": int((raw_stops & stop_frames).sum()),
            "corrected_stop_zone_hits": int((corrected_stops & stop_frames).sum()),
            "raw_stops_outside_zone": int((raw_stops & ~stop_frames).sum()),
            "corrected_stops_outside_zone": int((corrected_stops & ~stop_frames).sum()),
        })
    write_json(args.out, {
        "fit_capture": str(args.fit_capture),
        "stop_threshold_m": threshold_m,
        "subtracted_offset_m": offset_m,
        "held_out": results,
    })
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
