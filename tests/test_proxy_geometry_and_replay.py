"""Check geometry and deterministic proxy navigation using shared contracts.

Geometry uses optical-axis depth in metres and point coordinates in pixels.
Repeated proxy episodes use identical seeds and compare data independent of
execution timing.
Arbitrary decisions must go through the `develop` branch first — no ad-hoc
changes directly to `main`/master without a development PR.
"""

from pathlib import Path

import numpy as np

from common.configuration_loader import load_config
from common.sector_geometry_helpers import homography_from_corners, invert_homography, project_points
from common.shared_data_contracts import Condition
from defense.temporal_geometric_consistency_checker import GroundPlaneCheck
from eval.paired_trial_runner import run_episode
from sim.two_d_corridor_proxy_backend import ProxyBackend


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_ground_plane_scores_depth_across_image_columns() -> None:
    """A clean plane passes and a bias outside the center column flags."""
    height, width = 80, 100
    camera_height_m, focal_length_px, principal_row = 0.7, 60.0, 35
    detector = GroundPlaneCheck(
        camera_height_m=camera_height_m, focal_length_fy=focal_length_px,
        principal_point_cy=principal_row,
    )
    floor_depth = np.full((height, width), np.nan)
    lower_rows = np.arange(principal_row + 1, height)
    floor_depth[lower_rows] = (camera_height_m * focal_length_px / (lower_rows - principal_row))[:, None]
    assert not detector.flag(floor_depth)

    floor_depth[:, :width // 2] *= 1.5
    floor_depth[:, width // 2 + 1:] *= 1.5
    assert detector.flag(floor_depth)


def test_batched_homography_round_trip() -> None:
    """Recover two known projective transforms and invert both."""
    corners = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]])
    source = np.repeat(corners[None], 2, axis=0)
    known = np.array([[[2, 0, 10], [0, 2, 3], [0.02, 0.01, 1]], np.eye(3)])
    target = project_points(known, source)
    solved = homography_from_corners(source, target)
    np.testing.assert_allclose(solved, known, atol=1e-12)
    np.testing.assert_allclose(project_points(invert_homography(solved), target), source, atol=1e-12)


def test_same_proxy_seed_repeats_navigation_decisions(tmp_path: Path) -> None:
    """Re-run a clean proxy episode and compare complete decision logs."""
    config = load_config(PROJECT_ROOT)
    condition = Condition(name="clean")
    first_log = tmp_path / "first.jsonl"
    second_log = tmp_path / "second.jsonl"
    for output in (first_log, second_log):
        run_episode(config, condition, 64, ProxyBackend(config), step_log_path=output)

    assert first_log.read_bytes() == second_log.read_bytes()


def test_qualified_config_overrides_select_the_intended_file() -> None:
    """Apply section-qualified CLI settings and retain flat planner overrides."""
    config = load_config(PROJECT_ROOT, {
        "eval.seed": 73, "depth.device": "cpu", "robot.planner.k_v": 0.8,
        "calibration.window_tau": 9.0, "planner.goal_radius": 0.26,
    })
    assert config.eval.seed == 73
    assert config.depth.device == "cpu"
    assert config.robot.planner.k_v == 0.8
    assert config.robot.planner.goal_radius == 0.26
    assert config.calibration.window_tau == 9.0
