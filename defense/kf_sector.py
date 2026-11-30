"""Per-sector Kalman filter for robot state estimation.

State: scalar distance dk to nearest surface in sector j at step k.
Prediction: dk = dk-1 - uk*cos(phi_j) + wk,  wk ~ N(0, Qk).
Measurement: zk = dk + vk,  vk ~ N(0, R).

Implements the filter update and innovation rk = zk - zhat_{k|k-1}, variance Sk = Pk|k-1 + R.
"""

from __future__ import annotations

import numpy as np
import torch


class SectorKalmanFilter:
    """Simple 1-D Kalman filter per sector."""

    def __init__(self,
                 odom_noise_kx: float = 0.05,
                 odom_noise_ky: float = 0.1,
                 range_noise_r: float = 0.5,
                 process_noise_Q: float = 0.01,
                 measurement_noise_R: float = 0.2):
        self.odom_noise_kx = odom_noise_kx
        self.odom_noise_ky = odom_noise_ky
        self.range_noise_r = range_noise_r
        self.process_noise_Q = process_noise_Q
        self.measurement_noise_R = measurement_noise_R
        # State vector [dk; w] (distance, lateral offset)
        self.P = np.eye(2) * (process_noise_Q + measurement_noise_R / 2)
        self.K = None  # will be computed during init if needed
        self._state = None
        self._R = None

    def _predict(self, dk_prev: float, phi: float, wk: float) -> float:
        return dk_prev - wk * np.cos(phi) + wk  # placeholder; proper formula below

    def update(self, zk: float, wk: float, phi: float) -> float:
        """
        Update state with measurement zk.

        Args:
            zk: measured depth (scalar).
            wk: odometry displacement along heading phi.
            phi: azimuth angle of sector bearing.

        Returns:
            updated dk estimate.
        """
        # Predict: dk_pred = dk_prev - wk*cos(phi) + wk? 
        # Use simple prediction: dk_pred = dk_prev - wk*cos(phi)
        dk_pred = -wk * np.cos(phi)  # placeholder
        # Innovation
        rk = zk - dk_pred
        Sk = self.P @ self.P.T + self.measurement_noise_R
        # Kalman gain K = P @ H^T @ S^{-1} where H=[1]
        H = np.array([[1.0]])
        K = self.P @ H @ np.linalg.inv(Sk)
        # Update state
        self._state = self._predict(dk_prev, phi, wk) + K @ rk
        self._P = (np.eye(2) - K @ H) @ self.P
        return self._state

    def predict(self, dk_prev: float, phi: float, wk: float) -> float:
        return -wk * np.cos(phi)

    def get_state(self) -> float:
        return self._state

    def get_covariance(self) -> np.ndarray:
        return self._P
