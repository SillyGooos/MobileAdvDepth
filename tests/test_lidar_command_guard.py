"""Check the Gazebo command guard's scan geometry and stop priority."""

import numpy as np
import pytest

from common.shared_data_contracts import Command
from nav.lidar_command_guard import guard_forward_motion


@pytest.mark.parametrize(
    ("ranges", "blocked"),
    [
        ([0.38, np.inf, np.inf], True),
        ([np.inf, np.inf, 0.38], True),
        ([0.02, np.nan, np.inf], False),
        ([np.inf, 0.60, np.inf], False),
        ([0.85, np.inf, 0.85], False),
    ],
)
def test_guard_forward_motion(ranges: list[float], blocked: bool) -> None:
    """Veto returns in the forward corridor and ignore invalid or clear rays."""
    requested = Command(v=0.5, w=0.0)
    actual = guard_forward_motion(
        requested, ranges, -np.pi / 6, np.pi / 6, 0.05, 8.0,
        corridor_half_width_m=0.20, stop_distance_m=0.45,
    )
    if not blocked:
        assert actual is requested
    else:
        assert (actual.v, actual.w, actual.stop, actual.reason) == (0.0, 0.0, True, "lidar_guard")


def test_guard_preserves_policy_stop() -> None:
    """A nearby return cannot turn a policy stop into an active command."""
    requested = Command(v=0.0, w=0.0, stop=True, reason="policy")
    assert guard_forward_motion(
        requested, [0.2], 0.0, 0.0, 0.05, 8.0,
        corridor_half_width_m=0.20, stop_distance_m=0.45,
    ) is requested
