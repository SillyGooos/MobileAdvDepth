"""Verify the Kalman filter, NIS gate, response policy, and trial statistics.

The defense and response modules receive sector arrays in metres. The metrics
module pairs records by seed. All test inputs are synthetic and deterministic.
Arbitrary decisions must go through the `develop` branch first — no ad-hoc
changes directly to `main`/master without a development PR.
"""

import numpy as np
import pytest

from defense.nis_anomaly_gate import NISGate, calibrate
from defense.per_sector_kalman_filter import SectorKalmanFilter
from defense.temporal_geometric_consistency_checker import WindowedClosingTest
from eval.trial_metrics_calculator import paired_differences
from response.distance_aware_response_policy import ResponsePolicy


def test_kalman_prediction_update_and_exclusion() -> None:
    """Check the scalar posterior and verify exclusion preserves the prediction."""
    sector_filter = SectorKalmanFilter(
        R=0.5, Q=0.25, d_init=np.array([3.0]), P_init=np.array([0.25]),
    )
    forward_bearing = np.array([0.0])
    sector_filter.predict(0.5, forward_bearing)
    sector_filter.update(np.array([3.5]), np.array([True]))

    # The prior distance is 2.5 m and the Kalman gain is 0.5.
    assert sector_filter.d_hat[0] == pytest.approx(3.0)
    assert sector_filter.sigma[0] ** 2 == pytest.approx(0.25)

    sector_filter.predict(0.5, forward_bearing)
    innovation = sector_filter.update(
        np.array([7.0]), np.array([True]), exclude=np.array([True]),
    )
    assert not innovation.updated[0]
    assert sector_filter.d_hat[0] == pytest.approx(2.5)
    assert sector_filter.sigma[0] ** 2 == pytest.approx(0.5)


def test_nis_gate_matches_nominal_gaussian_rate() -> None:
    """Check mean NIS and the flag rate against the configured 1% level."""
    false_alarm_probability = 0.01
    innovation_variance = 4.0
    innovations = np.random.default_rng(0).normal(
        scale=np.sqrt(innovation_variance), size=50_000,
    )
    flags, nis_values = NISGate(alpha=false_alarm_probability)(
        innovations, innovation_variance,
    )
    assert np.mean(nis_values) == pytest.approx(1.0, abs=0.03)
    assert np.mean(flags) == pytest.approx(false_alarm_probability, abs=0.002)


def test_response_policy_brakes_latches_and_clears() -> None:
    """Verify speed and exclusion before, during, and after a latched stop."""
    policy = ResponsePolicy(n_stop=2, m_clear=2, v_max=0.5, decel=0.5, d_safe=0.5)
    flagged = np.array([True])
    clean = np.array([False])
    ranges = np.array([0.6])
    uncertainty = np.array([0.0])

    braking_command, excluded = policy.step(flagged, ranges, uncertainty)
    assert braking_command.v == pytest.approx(np.sqrt(0.1))
    assert not braking_command.stop
    np.testing.assert_array_equal(excluded, flagged)

    stopped_command, _ = policy.step(flagged, ranges, uncertainty)
    assert stopped_command.stop
    assert stopped_command.v == 0.0

    first_clear_command, _ = policy.step(clean, ranges, uncertainty)
    assert first_clear_command.stop
    recovered_command, excluded = policy.step(clean, ranges, uncertainty)
    assert not recovered_command.stop
    assert recovered_command.v == policy.v_max
    np.testing.assert_array_equal(excluded, clean)


def test_mcnemar_comparison_uses_only_shared_seeds() -> None:
    """Verify discordant pairs and the exact p-value for three shared seeds."""
    records = [
        {"seed": seed, "condition": condition, "collision": collision}
        for seed, condition, collision in [
            (1, "baseline", True), (1, "filtered", False),
            (2, "baseline", True), (2, "filtered", False),
            (3, "baseline", True), (3, "filtered", False),
            (4, "filtered", True),
        ]
    ]
    assert paired_differences(records, "baseline", "filtered") == {
        "n": 3, "b": 3, "c": 0, "p_value": 0.25,
    }


@pytest.mark.parametrize(
    ("measured_ranges_m", "expected_flag"),
    [
        ([3.0, 2.5, 2.0], False),
        ([4.0, 3.5, 3.0], False),
        ([3.0, 3.0, 3.0], True),
    ],
)
def test_temporal_detector_at_minimum_window(
    measured_ranges_m: list[float], expected_flag: bool,
) -> None:
    """Verify the shortest window distinguishes closing motion from frozen range."""
    detector = WindowedClosingTest(m=2, R=0.01, Q=0.0, tau=6.63)
    bearings_rad = np.array([0.0])
    valid = np.array([True])
    flags = [
        bool(detector.update(np.array([distance_m]), valid, travel_m, bearings_rad)[0])
        for distance_m, travel_m in zip(measured_ranges_m, (0.0, 0.5, 0.5), strict=True)
    ]
    assert flags == [False, False, expected_flag]


def test_kalman_initializes_once_using_noise_at_the_measured_range() -> None:
    """Initialize from the warm-up median and count each reading once."""
    sector_filter = SectorKalmanFilter(
        R=lambda ranges_m: np.square(0.05 + 0.02 * ranges_m),
        Q=0.0, n_sectors=1, init_n0=3,
    )
    valid = np.array([True])
    for range_m in (4.0, 5.0, 6.0):
        sector_filter.update(np.array([range_m]), valid)

    assert sector_filter.d_hat[0] == pytest.approx(5.0)
    assert sector_filter.sigma[0] ** 2 == pytest.approx((0.05 + 0.02 * 5.0) ** 2 / 3)


def test_nis_calibration_uses_requested_alpha() -> None:
    """Fit the requested percentile while retaining a diagnostic 99th percentile."""
    calibration = calibrate({"nis": np.arange(101)}, alpha=0.10)
    assert calibration.threshold == pytest.approx(90.0)
    assert calibration.p99 == pytest.approx(99.0)


def test_temporal_window_resets_after_accumulated_turn() -> None:
    """Gradual turns invalidate sector correspondence across the window."""
    detector = WindowedClosingTest(m=2, R=0.01, Q=0.0, tau=6.63, reset_on_turn_rad=0.15)
    valid = np.array([True])
    bearings_rad = np.array([0.0])
    for yaw_rad, range_m in ((0.0, 4.0), (0.1, 3.0)):
        detector.score_step(np.array([range_m]), valid, 0.0, bearings_rad, yaw=yaw_rad)

    scores = detector.score_step(np.array([2.0]), valid, 0.0, bearings_rad, yaw=0.2)
    assert np.isnan(scores[0])


def test_temporal_window_preserves_small_turn_across_heading_wrap() -> None:
    """Crossing ±pi does not clear an otherwise consistent angular history."""
    detector = WindowedClosingTest(m=2, R=0.01, Q=0.0, tau=6.63)
    valid = np.array([True])
    bearings_rad = np.array([0.0])
    for yaw_rad, travel_m, range_m in (
        (np.pi - 0.02, 0.0, 3.0),
        (-np.pi + 0.01, 0.5, 2.5),
        (-np.pi + 0.02, 0.5, 2.0),
    ):
        scores = detector.score_step(np.array([range_m]), valid, travel_m, bearings_rad, yaw=yaw_rad)

    assert scores[0] == pytest.approx(0.0)
