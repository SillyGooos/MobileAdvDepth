"""Temporal and geometric consistency tests as adversarial depth defenses.

Two core mechanisms:
  1. Windowed closing-distance test (compare odometric travel vs. depth decrease).
  2. Ground-plane check (analytic floor depth from camera intrinsics).

Both interfaces produce a binary flag per step that triggers the common response
policy: sector range propagated by odometry only; speed limited to avoid collision;
stop after N consecutive flags.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.stats import chi2


class WindowedClosingTest:
    """Compare measured decrease in range over a window with odometric travel.

    Equation (5) from proposal:
        e_k = (z_{k-m} - z_k) - sum_{i=k-m+1..k} ui,
        sigma_e^2 = 2*R + sum_{i=k-m+1..k} Q_i,
        flag if |e_k| / sigma_e > tau (chi-square threshold).
    """

    def __init__(self, m: int = 5,
                 R: float = 0.2,
                 Q: float = 0.01,
                 tau: Optional[float] = None):
        """
        Args:
            m: window size (steps).
            R: measurement noise variance (meters^2) — calibrated from clean data.
            Q: odometry process noise variance per step.
            tau: chi-square threshold; if None, use 99% quantile of chi2(1).
        """
        self.m = m
        self.R = R
        self.Q = Q
        self.tau = tau if tau is not None else float(chi2.ppf(0.99, 1))

    def __call__(self,
                 zk: float,
                 z_km: float,          # depth reading m steps ago
                 uk: float,            # odometric displacement this step
                 Q_k: Optional[float] = None) -> bool:
        """
        Args:
            zk: current depth-derived range.
            z_km: depth-derived range m steps ago.
            uk: odometric displacement this step (meters along bearing).
            Q_k: process noise variance this step (defaults to self.Q).

        Returns:
            True if flagged (closing speed inconsistent), False otherwise.
        """
        sigma_e2 = 2.0 * self.R + (Q_k if Q_k is not None else self.Q) * self.m
        e_k = (z_km - zk) - uk * self.m
        if sigma_e2 <= 0:
            return False
        ratio = abs(e_k) / np.sqrt(sigma_e2)
        return ratio > self.tau

    def last_error(self, zk: float, z_km: float, uk: float) -> float:
        """Return raw e_k for diagnostics."""
        sigma_e2 = 2.0 * self.R + self.Q * self.m
        return (z_km - zk) - uk * self.m


class GroundPlaneCheck:
    """Absolute geometry-based check using known camera height and intrinsics.

    The analytic depth of floor pixels at row v is approximately:
        z_gp(u) ≈ fy * h / (v - cy)
    where h = camera height, fy = focal length, cy = principal point row.

    The flag is raised when median relative error on floor pixels exceeds a threshold.
    """

    def __init__(self,
                 camera_height_m: float = 0.7,
                 focal_length_fy: Optional[float] = None,
                 principal_point_cy: Optional[int] = None,
                 ground_plane_threshold: float = 0.2):
        """
        Args:
            camera_height_m: robot camera height above ground.
            focal_length_fy: focal length in pixels; if None, use image width / (2*tan(fov/2)).
            principal_point_cy: cy pixel row; if None, use image height / 2.
            ground_plane_threshold: fractional error threshold; flag if median
                |ftheta(u) - zgp(u)| / zgp(u) > threshold.
        """
        self.camera_height_m = camera_height_m
        self.focal_length_fy = focal_length_fy
        self.principal_point_cy = principal_point_cy
        self.threshold = ground_plane_threshold

    def __call__(self,
                 depth_map: np.ndarray,
                 v_indices: Optional[np.ndarray] = None) -> bool:
        """Flag if floor pixels show large depth-prediction error.

        Args:
            depth_map: (H, W) float depth prediction.
            v_indices: rows to check; defaults to bottom half of image.

        Returns:
            True if ground-plane error > threshold, False otherwise.
        """
        h = self.camera_height_m
        H, W = depth_map.shape
        fy = self.focal_length_fy if self.focal_length_fy is not None else W / 2.0
        cy = self.principal_point_cy if self.principal_point_cy is not None else H / 2

        if v_indices is None:
            v_indices = np.arange(H // 2, H)

        # Analytic ground-plane depth
        vp = v_indices.astype(float)
        zgp = fy * h / (vp - cy)  # (N,)

        # Predicted depth at those rows
        pred = depth_map[v_indices, W // 2]  # sample centre pixel row
        # Guard against divide by zero
        nonzero = zgp != 0
        if not np.any(nonzero):
            return False

        rel_err = np.abs(pred[nonzero] - zgp[nonzero]) / zgp[nonzero]
        median_err = np.median(rel_err) if rel_err.size else 0.0
        return median_err > self.threshold
