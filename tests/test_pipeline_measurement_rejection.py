"""Verify that pipeline rejection reaches the navigation inputs.

The shared Observation contract supplies sector ranges to the pipeline. A
mocked ground-plane score triggers the same exclusion path used in operation.
Arbitrary decisions must go through the `develop` branch first — no ad-hoc
changes directly to `main`/master without a development PR.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np

from common.configuration_loader import load_config
from common.shared_data_contracts import Observation, Pose
from nav.perception_defense_planning_pipeline import Pipeline


def test_ground_rejection_excludes_uninitialized_ranges_from_planning() -> None:
    """The first rejected frame cannot supply ranges to the planner."""
    config = load_config(Path(__file__).resolve().parents[1])
    pipeline = Pipeline(config, defenses=("ground",))
    observation = Observation(
        ranges=np.full(config.robot.sector_count, 3.0),
        valid=np.ones(config.robot.sector_count, dtype=bool),
    )
    with (
        patch.object(pipeline.ground, "score", return_value=pipeline.ground.threshold + 1),
        patch.object(pipeline.planner, "step", wraps=pipeline.planner.step) as plan,
    ):
        result = pipeline.step(
            observation, Pose(0.0, 0.0, 0.0), (5.0, 0.0),
            u=0.0, yaw_delta=0.0, depth=np.empty((1, 1)),
        )

    assert np.all(result.defense.exclude)
    assert np.all(np.isnan(result.d_hat))
    assert np.all(np.isnan(plan.call_args.args[2]))
    assert not np.any(plan.call_args.args[3])
    assert result.command.v == 0.0
