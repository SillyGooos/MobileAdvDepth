#!/usr/bin/env python3
"""Replay NIS on matched Gazebo ranges along a fixed recorded trajectory."""

import argparse
import json
from math import cos, sin
from pathlib import Path

import numpy as np

from shared_cli_helpers import GAZEBO_CAMERA_OVERRIDES, ROOT, load_config
from common.execution_runtime_helpers import write_json
from nav.perception_defense_planning_pipeline import Pipeline
from nav.reactive_planner import wrap_angle


def replay(trace, config, source, *, exclude_flags=True, translate=True):
    """Score matched ranges using the production gate and stop policy."""
    pipeline = Pipeline(config, defenses=("nis",))
    exact_motion = all("prediction_motion" in row for row in trace)
    results = []
    previous = trace[0]
    for row in trace:
        if exact_motion:
            motion = row["prediction_motion"]
            travel, yaw_delta = motion["travel_m"], motion["yaw_delta_rad"]
        else:
            yaw_delta = wrap_angle(row["odom_yaw_rad"] - previous["odom_yaw_rad"])
            heading = previous["odom_yaw_rad"] + yaw_delta / 2
            x, y = row["world_xy"]
            previous_x, previous_y = previous["world_xy"]
            travel = (x - previous_x) * cos(heading) + (y - previous_y) * sin(heading)
        previous = row

        ranges = np.asarray(row["matched_depth"][source], dtype=float)
        valid = np.isfinite(ranges)
        kf = pipeline.kf
        kf.predict(travel if translate else 0.0, pipeline.phi, yaw_delta)
        innovation = kf.innovate(ranges, valid)
        flags, scores = pipeline.nis(innovation.r, innovation.S)
        flags &= valid
        command, excluded = pipeline.policy.step(flags, kf.d_hat, kf.sigma)
        if not exclude_flags:
            excluded = np.zeros_like(flags)
        kf.update(ranges, valid, exclude=excluded)
        kf.inflate(~valid | excluded)
        results.append({
            "timestamp_s": row["timestamp_s"],
            "world_xy": row["world_xy"],
            "travel_m": travel,
            "yaw_delta_rad": yaw_delta,
            "flagged_sectors": np.flatnonzero(flags).tolist(),
            "nis": [float(score) if np.isfinite(score) else None for score in scores],
            "safe_stop": command.stop,
        })

    return {
        "motion_source": "wheel_odometry" if exact_motion else "world_xy_and_odom_yaw",
        "frames": len(results),
        "flagged_frames": sum(bool(row["flagged_sectors"]) for row in results),
        "stop_frames": sum(row["safe_stop"] for row in results),
        "first_flag_frame": next((i for i, row in enumerate(results) if row["flagged_sectors"]), None),
        "first_stop_frame": next((i for i, row in enumerate(results) if row["safe_stop"]), None),
        "trace": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = load_config(ROOT, GAZEBO_CAMERA_OVERRIDES)
    runs = {}
    for path in args.inputs:
        trace = json.loads(path.read_text())["trace"]
        if not trace or any("matched_depth" not in row for row in trace):
            parser.error(f"{path} requires matched depth for every frame")
        runs[str(path)] = {
            source: {
                "production": replay(trace, config, source),
                "accept_flagged": replay(trace, config, source, exclude_flags=False),
                "no_translation": replay(trace, config, source, translate=False),
            }
            for source in ("reference_masked_m", "predicted_masked_m")
        }
    write_json(args.out, runs)


if __name__ == "__main__":
    main()
