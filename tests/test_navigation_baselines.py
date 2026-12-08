"""Check depth sectors, median filtering, and exact proxy oracle ranges.

The tests exercise the same sector and observation contracts that feed the
planner in evaluation. Distances are in metres and headings in radians.
Arbitrary decisions must go through the `develop` branch first — no ad-hoc
changes directly to `main`/master without a development PR.
"""

from pathlib import Path

import numpy as np

from common.configuration_loader import load_config
from common.shared_data_contracts import Condition, Observation, Pose
from nav.per_sector_range_extractor import extract_ranges
from nav.perception_defense_planning_pipeline import Pipeline
from sim.two_d_corridor_proxy_backend import ProxyBackend


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_sector_extraction_converts_wall_depth_to_ray_ranges() -> None:
    """Verify expected range to a front-facing wall and reject an empty sector."""
    config = load_config(PROJECT_ROOT)
    intrinsics = config.robot.intrinsics()
    sectors = config.sector_table
    wall_depth_m = 2.0
    depth = np.full((intrinsics.height, intrinsics.width), wall_depth_m)
    first_column, end_column = sectors.bounds[0]
    depth[:, first_column:end_column] = np.nan

    ranges, valid = extract_ranges(depth, intrinsics, sectors)
    assert not valid[0]
    assert np.isnan(ranges[0])
    assert np.all(valid[1:])
    np.testing.assert_allclose(ranges[1:], wall_depth_m / np.cos(sectors.bearings[1:]), rtol=1e-6)


def test_median_baseline_uses_three_frames_and_resets() -> None:
    """Reject a one-frame spike while preserving current sector validity."""
    config = load_config(PROJECT_ROOT)
    pipeline = Pipeline(config, range_estimator="median")
    pose = Pose(0.0, 0.0, 0.0)
    goal = (5.0, 0.0)
    sector_count = config.robot.sector_count
    for measured_range_m in (2.0, 2.0, 7.0):
        valid = np.ones(sector_count, dtype=bool)
        valid[0] = measured_range_m != 7.0
        observation = Observation(np.full(sector_count, measured_range_m), valid)
        output = pipeline.step(observation, pose, goal, u=0.0, yaw_delta=0.0)

    assert np.isnan(output.d_hat[0])
    np.testing.assert_allclose(output.d_hat[1:], 2.0)
    assert np.all(np.isnan(output.sigma))

    pipeline.reset()
    observation = Observation(np.full(sector_count, 4.0), np.ones(sector_count, dtype=bool))
    output = pipeline.step(observation, pose, goal, u=0.0, yaw_delta=0.0)
    np.testing.assert_allclose(output.d_hat, 4.0)


def test_oracle_baseline_returns_exact_proxy_ray_distances() -> None:
    """A centered view of the kiosk returns analytic range for visible rays."""
    config = load_config(PROJECT_ROOT)
    backend = ProxyBackend(config)
    backend.reset(
        Condition(
            name="clean__oracle", range_estimator="oracle",
            params={"layout": 0, "start_x": 4.0, "start_y": 2.0, "start_theta": 0.0},
        ),
        seed=42,
    )
    observation = backend.observe()
    kiosk_distance_m = 1.0
    kiosk_sectors = np.abs(np.tan(backend.phi)) < 0.4
    assert np.any(kiosk_sectors)
    assert np.all(observation.valid[kiosk_sectors])
    np.testing.assert_allclose(
        observation.ranges[kiosk_sectors],
        kiosk_distance_m / np.cos(backend.phi[kiosk_sectors]),
        rtol=1e-6,
    )


def test_floor_mask_keeps_obstacle_pixels_below_horizon() -> None:
    """A level-camera mask discards flat ground while retaining obstacle faces."""
    config = load_config(PROJECT_ROOT)
    intrinsics = config.robot.intrinsics()
    sectors = config.sector_table
    camera_height_m = config.robot.camera_height_m
    rows = np.arange(intrinsics.height)
    below_horizon = rows > intrinsics.cy
    depth = np.full((intrinsics.height, intrinsics.width), 8.0)
    depth[below_horizon] = (
        camera_height_m * intrinsics.fy / (rows[below_horizon] - intrinsics.cy)
    )[:, None]
    # A vertical obstacle starts below the horizon. A crop that removes all
    # lower image rows would miss it.
    first_column, last_column = sectors.bounds[sectors.count // 2]
    depth[300:400, first_column:last_column] = 1.0

    baseline, _ = extract_ranges(depth, intrinsics, sectors, convert_to_ray=False)
    masked, valid = extract_ranges(
        depth, intrinsics, sectors, convert_to_ray=False, camera_height_m=camera_height_m,
    )
    assert baseline[0] < 2.0
    assert valid.all()
    assert masked[0] == 8.0
    assert masked[sectors.count // 2] == 1.0


def test_sector_diagnostics_distinguish_missing_pixels_from_out_of_range() -> None:
    """Record why missing sectors were rejected without changing extraction."""
    cfg = load_config(PROJECT_ROOT)
    intrinsics = cfg.robot.intrinsics()
    sectors = cfg.sector_table
    depth = np.full((intrinsics.height, intrinsics.width), 9.0)
    start, end = sectors.bounds[0]
    depth[:, start:end] = np.nan
    diagnostics = {}
    ranges, valid = extract_ranges(
        depth, intrinsics, sectors, diagnostics=diagnostics,
        camera_height_m=cfg.robot.camera_height_m, max_range=8.0,
    )
    assert diagnostics["usable_pixels"][0] == 0
    assert diagnostics["range_before_limits_m"][0] is None
    assert diagnostics["usable_pixels"][1] > 20
    assert diagnostics["range_before_limits_m"][1] > 8.0
    assert not valid.any()
    assert np.isnan(ranges).all()


def test_capping_far_predictions_preserves_missing_and_near_ranges() -> None:
    """Cap only finite, supported predictions beyond the configured limit."""
    cfg = load_config(PROJECT_ROOT)
    intrinsics = cfg.robot.intrinsics()
    sectors = cfg.sector_table
    depth = np.full((intrinsics.height, intrinsics.width), 9.0)
    for index, value in enumerate((np.nan, 0.25, 0.01)):
        start, end = sectors.bounds[index]
        depth[:, start:end] = value
    diagnostics = {}
    ranges, valid = extract_ranges(
        depth, intrinsics, sectors, camera_height_m=cfg.robot.camera_height_m,
        max_range=8.0, cap_far_ranges=True, diagnostics=diagnostics,
    )
    assert not valid[0] and np.isnan(ranges[0])
    assert valid[1] and ranges[1] < cfg.robot.planner.d_hard_stop
    assert not valid[2] and np.isnan(ranges[2])
    assert valid[3] and ranges[3] == 8.0
    assert diagnostics["range_before_limits_m"][3] > 8.0
