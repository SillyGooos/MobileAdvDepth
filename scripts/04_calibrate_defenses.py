#!/usr/bin/env python3
"""Fit proxy NIS and temporal thresholds from clean episodes.

The paired runner collects scores from the pipeline against ProxyBackend.
A JSON report records candidate thresholds and closed-loop false alarms on
held-out clean seeds. Range/process noise and ground-plane settings in
config/calibration.yaml are unchanged by this command.
Arbitrary decisions must go through the `develop` branch first — no ad-hoc
changes directly to `main`/master without a development PR.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np

from shared_cli_helpers import base_parser, load

from common.configuration_loader import ProjectConfig, config_hash
from common.execution_runtime_helpers import write_json
from eval.experiment_conditions import select_conditions
from eval.paired_trial_runner import default_seeds, run_episode
from sim.two_d_corridor_proxy_backend import ProxyBackend


DEFAULT_SEEDS_PER_SPLIT = 10
DEFAULT_FRAME_FALSE_ALARM_RATE = 0.05
SCORE_THRESHOLDS = {"nis": "nis_threshold", "temporal": "window_tau"}


def fit_clean_thresholds(
    config: ProjectConfig, seeds: list[int], target_frame_rate: float,
) -> tuple[dict[str, float], dict[str, int]]:
    """Return candidate thresholds and finite frame counts for clean episodes.

    Collect the largest finite score in each frame with the gates disabled.
    Each gate gets half the frame false-alarm budget because a flag from either
    gate is enough to trigger the response. Fit seeds provide no validation.
    """
    monitor_config = replace(
        config, calibration=replace(config.calibration, nis_threshold=np.inf, window_tau=np.inf),
    )
    frame_maxima: dict[str, list[float]] = {score: [] for score in SCORE_THRESHOLDS}

    def collect_frame(scores: dict[str, np.ndarray]) -> None:
        """Append the maximum finite sector score per detector, if available."""
        for detector_name, maxima in frame_maxima.items():
            detector_scores = scores[detector_name]
            finite_scores = detector_scores[np.isfinite(detector_scores)]
            if finite_scores.size:
                maxima.append(float(np.max(finite_scores)))

    condition, = select_conditions(["clean__nis+temporal"])
    for seed in seeds:
        run_episode(
            monitor_config, condition, seed, ProxyBackend(monitor_config),
            observe_scores=collect_frame,
        )

    tail_probability = target_frame_rate / len(SCORE_THRESHOLDS)
    thresholds = {}
    frame_counts = {}
    for score_name, setting_name in SCORE_THRESHOLDS.items():
        maxima = frame_maxima[score_name]
        if len(maxima) * tail_probability < 1:
            raise ValueError(f"too few scored {score_name} frames for the requested false-alarm rate")
        thresholds[setting_name] = float(np.quantile(maxima, 1 - tail_probability, method="higher"))
        frame_counts[score_name] = len(maxima)
    return thresholds, frame_counts


def evaluate_clean_gates(config: ProjectConfig, seeds: list[int]) -> dict[str, int | float]:
    """Measure combined gate flags and navigation outcomes on clean validation seeds."""
    condition, = select_conditions(["clean__nis+temporal"])
    frame_count = flagged_count = goals = collisions = safe_stops = 0
    for seed in seeds:
        record, steps = run_episode(config, condition, seed, ProxyBackend(config))
        frame_count += len(steps)
        flagged_count += sum(step.flagged for step in steps)
        goals += record.goal
        collisions += record.collision
        safe_stops += record.safe_stop
    return {
        "frames": frame_count,
        "flagged_frames": flagged_count,
        "false_alarm_rate": flagged_count / frame_count,
        "goals": goals,
        "collisions": collisions,
        "safe_stops": safe_stops,
    }


def main() -> int:
    """Parse arguments, fit thresholds, and write a held-out comparison report."""
    parser = base_parser("Calibrate NIS and temporal thresholds on the clean proxy")
    parser.add_argument(
        "--target-false-alarm-rate", type=float, default=DEFAULT_FRAME_FALSE_ALARM_RATE,
        help="combined frame false-alarm target as a fraction (default: 0.05)",
    )
    arguments = parser.parse_args()
    seeds_per_split = DEFAULT_SEEDS_PER_SPLIT if arguments.limit is None else arguments.limit
    target_rate = arguments.target_false_alarm_rate
    if seeds_per_split < 1:
        parser.error("--limit must be at least 1")
    if not 0 < target_rate < 1:
        parser.error("--target-false-alarm-rate must be between 0 and 1")

    config = load(arguments)
    seeds = default_seeds(config, 2 * seeds_per_split)
    fit_seeds, validation_seeds = seeds[:seeds_per_split], seeds[seeds_per_split:]
    try:
        thresholds, frame_counts = fit_clean_thresholds(config, fit_seeds, target_rate)
    except ValueError as error:
        parser.error(str(error))
    candidate_config = replace(config, calibration=replace(config.calibration, **thresholds))
    report = {
        "config_hash": config_hash(config),
        "target_frame_false_alarm_rate": target_rate,
        "fit_seeds": fit_seeds,
        "fit_scored_frames": frame_counts,
        "validation_seeds": validation_seeds,
        "thresholds": thresholds,
        "prior_validation": evaluate_clean_gates(config, validation_seeds),
        "candidate_validation": evaluate_clean_gates(candidate_config, validation_seeds),
    }
    output_path = (
        Path(arguments.out) if arguments.out else config.path(config.eval.output_dir) / "defense_calibration.json"
    )
    write_json(output_path, report)
    print(f"wrote {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
