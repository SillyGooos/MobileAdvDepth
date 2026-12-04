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
