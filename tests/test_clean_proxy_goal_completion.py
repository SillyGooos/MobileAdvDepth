"""Verify clean proxy goal completion using the simulator's measured position.

The paired runner drives the odometry-based navigation pipeline against
ProxyBackend, which reports the true terminal position in metres.
Arbitrary decisions must go through the `develop` branch first — no ad-hoc
changes directly to `main`/master without a development PR.
"""

from pathlib import Path

import numpy as np
import pytest

from common.configuration_loader import load_config
from common.shared_data_contracts import Command, Condition, Pose
from eval.paired_trial_runner import run_episode
from nav.reactive_planner import ReactivePlanner
from sim.two_d_corridor_proxy_backend import ProxyBackend


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASELINE_SEEDS = (*range(42, 52), 64)


@pytest.mark.parametrize("seed", BASELINE_SEEDS)
def test_clean_proxy_reaches_ground_truth_goal(seed: int) -> None:
    """Require a collision-free arrival within the configured radius for each seed."""
    config = load_config(PROJECT_ROOT)
    backend = ProxyBackend(config)
    record, _ = run_episode(config, Condition(name="clean"), seed, backend)

    assert not record.collision
    assert record.goal, f"seed {seed} stopped {record.final_distance_to_goal:.3f} m from goal"
    assert record.final_distance_to_goal <= config.robot.planner.goal_radius


def test_planner_defaults_to_stopping_at_the_estimated_goal() -> None:
    """Preserve standalone planner behavior when no backend confirms arrival."""
    config = load_config(PROJECT_ROOT).robot.planner
    planner = ReactivePlanner(config)
    pose = Pose(x=0.0, y=0.0, theta=0.0)
    command = planner.step(pose, (config.goal_radius / 2, 0.0), np.array([2.0]), np.array([True]))

    assert command == Command(v=0.0, w=0.0, stop=True, reason="goal")


def test_backend_goal_confirmation_preserves_safety_stops() -> None:
    """Even near the estimated goal, safety commands still prevent translation."""
    config = load_config(PROJECT_ROOT).robot.planner
    planner = ReactivePlanner(config, stop_at_estimated_goal=False)
    pose = Pose(x=0.0, y=0.0, theta=0.0)
    goal = (config.goal_radius / 2, 0.0)
    clear_range = np.array([2.0])
    valid = np.array([True])
    policy_stop = Command(v=0.0, w=0.0, stop=True, reason="perception_unreliable")

    assert planner.step(pose, goal, clear_range, valid).v > 0.0
    assert planner.step(pose, goal, clear_range, valid, policy_cmd=policy_stop) == policy_stop

    obstacle_stop = planner.step(
        pose, goal, clear_range, valid, raw_ranges=np.array([config.d_hard_stop / 2]),
    )
    assert obstacle_stop.v == 0.0
    assert obstacle_stop.reason == "hard_stop"


def test_hard_stop_holds_turn_direction_until_ranges_clear() -> None:
    """Changing the longest ray cannot reverse a turn while still blocked."""
    config = load_config(PROJECT_ROOT).robot.planner
    bearings_rad = np.array([-0.4, 0.0, 0.4])
    planner = ReactivePlanner(config, bearings=bearings_rad)
    pose = Pose(0.0, 0.0, 0.0)
    goal = (5.0, 0.0)
    clear_ranges = np.full(3, 4.0)
    valid = np.ones(3, dtype=bool)
    blocked_range = config.d_hard_stop / 2

    first = planner.step(
        pose, goal, clear_ranges, valid, raw_ranges=np.array([4.0, 3.0, blocked_range]),
    )
    second = planner.step(
        pose, goal, clear_ranges, valid, raw_ranges=np.array([blocked_range, 3.0, 4.0]),
    )
    recovered = planner.step(pose, goal, clear_ranges, valid, raw_ranges=clear_ranges)

    assert first.v == second.v == 0.0
    assert first.w == second.w == config.w_max
    assert first.reason == second.reason == "hard_stop"
    assert recovered.v > 0.0
    assert recovered.w > 0.0


def test_avoidance_turn_speed_cap_applies_until_heading_aligns() -> None:
    """Cap translation while steering toward an avoidance heading."""
    config = load_config(PROJECT_ROOT, {"robot.planner.avoid_turn_v_max": 0.10}).robot.planner
    planner = ReactivePlanner(config, bearings=np.array([-0.4, 0.0, 0.4]))
    valid = np.ones(3, dtype=bool)
    goal = (5.0, 0.0)
    pose = Pose(0.0, 0.0, 0.0)
    blocked = np.array([4.0, 1.5, 3.0])
    turning = planner.step(pose, goal, blocked, valid)
    aligned = planner.step(
        Pose(0.0, 0.0, np.deg2rad(config.avoid_angle_deg)), goal, blocked, valid,
    )
    assert turning.avoidance_turn_active
    assert turning.v == 0.10
    assert turning.w == config.w_max
    assert not aligned.avoidance_turn_active
    assert aligned.v == config.v_max
    assert aligned.w == pytest.approx(0.0)


def test_avoidance_speed_cap_does_not_limit_goal_steering() -> None:
    """Keep ordinary goal steering at normal speed even while turning."""
    config = load_config(PROJECT_ROOT, {"robot.planner.avoid_turn_v_max": 0.10}).robot.planner
    planner = ReactivePlanner(config, bearings=np.array([-0.4, 0.0, 0.4]))
    command = planner.step(Pose(0.0, 0.0, 0.0), (5.0, 2.0), np.full(3, 4.0),
                           np.ones(3, dtype=bool))
    assert not command.avoidance_turn_active
    assert command.v == config.v_max
    assert command.w > 0.0


@pytest.mark.parametrize(
    "raw_goal_range, exit_clearance, resumes_goal",
    [(4.0, None, True), (1.5, None, False), (np.nan, None, False),
     (2.5, None, False), (2.5, 2.0, True)],
)
def test_avoidance_exit_requires_current_goal_clearance(
    raw_goal_range: float, exit_clearance: float | None, resumes_goal: bool,
) -> None:
    """Allow an observed clear goal direction to end a completed detour."""
    config = load_config(PROJECT_ROOT, {
        "robot.planner.d_avoid": 3.0,
        "robot.planner.avoid_exit_on_clear_goal": True,
        "robot.planner.avoid_goal_exit_clearance_m": exit_clearance,
    }).robot.planner
    bearings = np.linspace(-0.6, 0.6, 9)
    planner = ReactivePlanner(config, bearings=bearings)
    valid = np.ones(9, dtype=bool)
    goal = (6.0, 0.0)
    ranges = np.full(9, 4.0)
    ranges[4] = 1.5
    planner.step(Pose(0.0, 0.0, 0.0), goal, ranges, valid)
    ranges[4] = 4.0
    ranges[2] = 1.5
    raw_ranges = ranges.copy()
    raw_ranges[7] = raw_goal_range
    command = planner.step(
        Pose(0.0, 0.0, np.deg2rad(30)), goal, ranges, valid,
        raw_ranges=raw_ranges, travel=config.avoid_commit_m,
    )
    assert (command.w < -0.1) == resumes_goal


def test_completed_detour_scans_for_goal_before_moving() -> None:
    """Turn toward the off-camera goal at rest and wait for clear current depth."""
    config = load_config(PROJECT_ROOT, {
        "robot.planner.avoid_exit_on_clear_goal": True,
        "robot.planner.avoid_scan_for_goal": True,
    }).robot.planner
    planner = ReactivePlanner(config, bearings=np.linspace(-0.6, 0.6, 9))
    valid = np.ones(9, dtype=bool)
    ranges = np.full(9, 4.0)
    ranges[4] = 1.5
    goal = (6.0, 0.0)
    planner.step(Pose(0.0, 0.0, 0.0), goal, ranges, valid)
    scan = planner.step(Pose(2.0, 2.0, 0.5), goal, ranges, valid, travel=config.avoid_commit_m)
    assert scan.v == 0.0 and scan.w < 0.0
    assert scan.reason == "scan_for_goal"
    assert scan.avoidance_heading_rad is not None

    aligned = Pose(2.0, 2.0, scan.avoidance_heading_rad)
    blocked = planner.step(aligned, goal, ranges, valid)
    assert blocked.v == 0.0 and blocked.reason == "scan_for_goal"
    clear = planner.step(aligned, goal, np.full(9, 4.0), valid)
    assert clear.v > 0.0 and clear.avoidance_heading_rad is None
