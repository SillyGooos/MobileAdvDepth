"""Verify the fast wheel-odometry controller for camera-selected headings."""

from math import pi, radians

import pytest

from common.configuration_loader import PlannerConfig
from common.shared_data_contracts import Command
from nav.odometry_steering import track_avoidance_heading


def test_translation_waits_for_heading_and_yaw_rate_to_settle() -> None:
    """A turn can start, settle, or reverse while keeping the same depth guidance."""
    guidance = Command(v=0.2, w=0.5, avoidance_heading_rad=radians(30))
    planner = PlannerConfig(w_max=0.5)

    turning = track_avoidance_heading(guidance, planner, 0.0, 0.0, 0.5, 0.05)
    coasting = track_avoidance_heading(guidance, planner, radians(30), 0.5, 0.5, 0.05)
    overshot = track_avoidance_heading(guidance, planner, radians(40), 0.5, 0.5, 0.05)
    settled = track_avoidance_heading(guidance, planner, radians(31), 0.01, 0.5, 0.05)

    assert turning.v == coasting.v == overshot.v == 0.0
    assert turning.w == 0.5
    assert coasting.w == 0.0
    assert overshot.w < 0.0
    assert settled.v == 0.2
    assert settled.w == 0.0


@pytest.mark.parametrize(("depth_age", "odom_age"), [(1.6, 0.0), (0.1, 0.3)])
def test_steering_stops_when_inputs_are_stale(depth_age: float, odom_age: float) -> None:
    """A missing camera or odometry update cannot leave a turn command running."""
    result = track_avoidance_heading(
        Command(v=0.2, w=0.5, avoidance_heading_rad=pi),
        PlannerConfig(), 0.0, 0.0, depth_age, odom_age,
    )
    assert result == Command(v=0.0, w=0.0, stop=True, reason="steering_input_stale")


def test_steering_preserves_perception_stop_and_ordinary_commands() -> None:
    """Only an avoidance heading adds odometry feedback to a planner command."""
    for guidance in (
        Command(v=0.0, w=0.3, reason="hard_stop"),
        Command(v=0.0, w=0.0, stop=True, avoidance_heading_rad=pi),
        Command(v=0.2, w=-0.1),
    ):
        assert track_avoidance_heading(
            guidance, PlannerConfig(), 0.0, 0.0, 0.5, 0.05,
        ) is guidance
