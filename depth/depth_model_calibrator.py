"""Calibrate depth estimator on clean simulated scenes."""

from __future__ import annotations

from typing import Tuple

import numpy as np


def estimate_range_noise(depths: np.ndarray, floor_mask: np.ndarray | None = None) -> float:
    """Estimate depth measurement noise R (meters).

    Args:
        depths: (H, W) float array of depth predictions.
        floor_mask: optional boolean mask for floor pixels; noise may differ there.

    Returns:
        R: range noise standard deviation in meters (scalar or per-pixel vector).
    """
    valid = depths[~np.isnan(depths)]
    if valid.size == 0:
        return 0.0
    return float(np.clip(np.std(valid), 0.0, 0.5))


def estimate_odom_noise(x: np.ndarray, y: np.ndarray, theta: np.ndarray) -> Tuple[float, float]:
    """Estimate odometry noise model Q (process noise covariance scalar diagonal).

    Args:
        x: (T,) forward displacement estimates.
        y: (T,) lateral displacement estimates.
        theta: (T,) heading estimates.

    Returns:
        qx, qy: scalar process noise std devs.
    """
    return 0.05, 0.1  # placeholder; calibrate from noise model


def summarize_depth_errors(
    predicted_depth_m: np.ndarray, reference_depth_m: np.ndarray,
) -> dict[str, int | float]:
    """Measure signed bias and error spread from aligned metric depth arrays.

    Both arrays can hold one frame or a stack. Only finite positive pairs
    contribute. Positive bias means the prediction is farther than the reference.
    """
    predicted_depth_m = np.asarray(predicted_depth_m, dtype=np.float64)
    reference_depth_m = np.asarray(reference_depth_m, dtype=np.float64)
    if predicted_depth_m.shape != reference_depth_m.shape:
        raise ValueError("prediction and reference must have matching shapes")
    valid = (
        np.isfinite(predicted_depth_m) & np.isfinite(reference_depth_m)
        & (predicted_depth_m > 0) & (reference_depth_m > 0)
    )
    if not np.any(valid):
        raise ValueError("no valid positive depth pairs")
    errors_m = predicted_depth_m[valid] - reference_depth_m[valid]
    return {
        "valid_pixels": int(errors_m.size),
        "bias_m": float(np.mean(errors_m)),
        "residual_std_m": float(np.std(errors_m)),
        "mae_m": float(np.mean(np.abs(errors_m))),
        "rmse_m": float(np.sqrt(np.mean(np.square(errors_m)))),
    }


def summarize_depth_by_distance(
    predicted_depth_m: np.ndarray, reference_depth_m: np.ndarray, edges_m: np.ndarray,
) -> dict[str, object]:
    """Bin clean errors by reference range and fit a nonnegative noise model.

    Edges are finite, strictly increasing metres. Each bin includes its lower
    edge and excludes its upper edge. Bins with fewer than two valid pairs
    contribute counts but are excluded from the standard-deviation fit.
    """
    from scipy.optimize import nnls

    edges_m = np.asarray(edges_m, dtype=float)
    if edges_m.ndim != 1 or len(edges_m) < 2 or not np.all(np.isfinite(edges_m)):
        raise ValueError("distance bins require at least two finite edges")
    if edges_m[0] < 0 or not np.all(np.diff(edges_m) > 0):
        raise ValueError("distance bin edges must be nonnegative and strictly increasing")
    predicted_depth_m = np.asarray(predicted_depth_m)
    reference_depth_m = np.asarray(reference_depth_m)
    if predicted_depth_m.shape != reference_depth_m.shape:
        raise ValueError("prediction and reference must have matching shapes")
    valid = np.isfinite(predicted_depth_m) & np.isfinite(reference_depth_m)
    valid &= (predicted_depth_m > 0) & (reference_depth_m > 0)

    bins = []
    fit_rows = []
    for lower_m, upper_m in zip(edges_m[:-1], edges_m[1:], strict=True):
        selected = valid & (reference_depth_m >= lower_m) & (reference_depth_m < upper_m)
        count = int(np.count_nonzero(selected))
        row = {"lower_m": float(lower_m), "upper_m": float(upper_m), "valid_pixels": count}
        if count:
            predicted = predicted_depth_m[selected]
            reference = reference_depth_m[selected]
            errors = summarize_depth_errors(predicted, reference)
            mean_distance_m = float(np.mean(reference))
            row.update(errors, mean_reference_m=mean_distance_m)
            if count >= 2:
                fit_rows.append((mean_distance_m, errors["residual_std_m"], np.sqrt(count)))
        bins.append(row)

    range_noise = None
    if len(fit_rows) >= 2:
        distances_m, residual_stds_m, weights = np.asarray(fit_rows).T
        model_terms = np.column_stack((weights, distances_m * weights))
        coefficients, _ = nnls(model_terms, residual_stds_m * weights)
        range_noise = {"a": float(coefficients[0]), "b": float(coefficients[1])}
    return {"bins": bins, "range_noise": range_noise}
