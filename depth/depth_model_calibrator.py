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
