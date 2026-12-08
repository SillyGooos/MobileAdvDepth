#!/usr/bin/env python3
"""Compare camera range estimators on an aligned Gazebo capture."""

from math import cos, sin
from pathlib import Path

import numpy as np

from shared_cli_helpers import base_parser, load, uses_square_gazebo_camera
from common.configuration_loader import config_hash
from common.execution_runtime_helpers import write_json
from common.shared_data_contracts import Observation, Pose
from nav.per_sector_range_extractor import extract_ranges
from nav.perception_defense_planning_pipeline import Pipeline
from nav.reactive_planner import wrap_angle


TURN_RATE_RAD_S = 0.10
MIN_STRAIGHT_SPEED_M_S = 0.02


def motion_phase(travel, yaw_delta, elapsed):
    """Label motion by observed wheel odometry at the image cadence."""
    if abs(yaw_delta) / elapsed >= TURN_RATE_RAD_S:
        return "turning"
    if abs(travel) / elapsed >= MIN_STRAIGHT_SPEED_M_S:
        return "straight"
    return "stationary"


def score(reference, estimates, phases):
    """Use identical finite sector samples for all estimators in each phase."""
    supported = np.isfinite(reference)
    for values in estimates.values():
        supported &= np.isfinite(values)
    result = {}
    for phase in ("all", "straight", "turning", "stationary"):
        valid = supported if phase == "all" else supported & (phases == phase)[:, None]
        row = {"frames": int(valid.any(axis=1).sum()), "sector_samples": int(valid.sum())}
        for name, values in estimates.items():
            residual = values[valid] - reference[valid]
            row[name] = {"mae_m": float(np.abs(residual).mean()), "bias_m": float(residual.mean())} if residual.size else None
        result[phase] = row
    return result


def replay(config, stamps, poses, predicted, reference):
    """Replay the real median and undefended Kalman range pipelines."""
    estimators = {
        "median": Pipeline(config, range_estimator="median"),
        "kalman": Pipeline(config, range_estimator="kalman"),
    }
    camera = config.robot.intrinsics()
    options = dict(max_range=config.robot.max_range, camera_height_m=config.robot.camera_height_m)
    ranges, phases = [], []
    previous = Pose(*poses[0])
    previous_stamp = stamps[0]
    for index, (stamp, coordinates, predicted_depth, reference_depth) in enumerate(
        zip(stamps, poses, predicted, reference, strict=True)
    ):
        pose = Pose(*coordinates)
        yaw_delta = wrap_angle(pose.theta - previous.theta)
        heading = previous.theta + yaw_delta / 2
        travel = (pose.x - previous.x) * cos(heading) + (pose.y - previous.y) * sin(heading)
        predicted_ranges, valid = extract_ranges(
            predicted_depth, camera, config.sector_table, cap_far_ranges=True, **options
        )
        reference_ranges, _ = extract_ranges(reference_depth, camera, config.sector_table, **options)
        raw = np.where(valid, predicted_ranges, np.nan)
        observation = Observation(predicted_ranges, valid, stamp=float(stamp))
        frame = {"reference": reference_ranges, "raw": raw}
        for name, pipeline in estimators.items():
            output = pipeline.step(observation, pose, (0.0, 0.0), travel, yaw_delta)
            frame[name] = np.where(np.isfinite(output.d_hat), output.d_hat, raw)
        ranges.append(frame)
        phases.append(motion_phase(travel, yaw_delta, stamp - previous_stamp) if index else "stationary")
        previous, previous_stamp = pose, stamp
    return {name: np.stack([frame[name] for frame in ranges]) for name in ranges[0]}, np.asarray(phases)


def main():
    parser = base_parser(__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--figure", type=Path, required=True)
    args = parser.parse_args()
    if not args.out:
        parser.error("--out is required")
    with np.load(args.capture, allow_pickle=False) as archive:
        stamps = archive["timestamp_s"]
        poses = archive["odom_pose"]
        predicted = archive["predicted_depth_m"]
        reference = archive["reference_depth_m"]
    config = load(args, gazebo_camera=uses_square_gazebo_camera(predicted.shape))
    camera = config.robot.intrinsics()
    if (stamps.ndim != 1 or not stamps.size or not np.all(np.isfinite(stamps))
            or np.any(np.diff(stamps) <= 0) or poses.shape != (len(stamps), 3)
            or not np.all(np.isfinite(poses))
            or predicted.shape != (len(stamps), camera.height, camera.width)
            or reference.shape != predicted.shape):
        parser.error("capture must contain aligned depth, odometry, and strictly increasing timestamps")
    ranges, phases = replay(config, stamps, poses, predicted, reference)
    metrics = score(ranges["reference"], {name: ranges[name] for name in ("raw", "median", "kalman")}, phases)
    center = config.robot.sector_count // 2
    write_json(Path(args.out), {
        "capture": str(args.capture), "config_hash": config_hash(config),
        "turn_rate_rad_s": TURN_RATE_RAD_S, "min_straight_speed_m_s": MIN_STRAIGHT_SPEED_M_S,
        "metrics": metrics, "time_s": (stamps - stamps[0]).tolist(), "motion_phase": phases.tolist(),
        "center_sector": center,
        "ranges_m": {name: np.where(np.isfinite(values), values, None).tolist()
                     for name, values in ranges.items()},
    })

    import matplotlib.pyplot as plt

    time = stamps - stamps[0]
    figure, (timeline, bars) = plt.subplots(2, 1, figsize=(10, 6), layout="constrained")
    colors = dict(reference="#222222", raw="#3b79a6", median="#dd902f", kalman="#9a4166")
    for name, values in ranges.items():
        timeline.plot(time, values[:, center], label=name.title(), color=colors[name], linewidth=1.5)
    timeline.fill_between(time, 0, 1, where=phases == "turning",
                          transform=timeline.get_xaxis_transform(), color="0.7", alpha=.25,
                          label="Turning")
    timeline.set(title=f"Range in forward sector {center}", xlabel="Capture time (s)", ylabel="Range (m)")
    timeline.legend(ncol=5)
    categories = ("all", "straight", "turning")
    offsets = np.arange(len(categories))
    for shift, name in zip((-.24, 0, .24), ("raw", "median", "kalman"), strict=True):
        bars.bar(offsets + shift, [metrics[phase][name]["mae_m"] if metrics[phase][name] else np.nan
                                  for phase in categories], .24, color=colors[name])
    bars.set(xticks=offsets, xticklabels=[phase.title() for phase in categories],
             ylabel="Mean absolute sector error (m)", title="Identical supported samples for all estimators")
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.figure, dpi=160)
    print(metrics)


if __name__ == "__main__":
    main()
