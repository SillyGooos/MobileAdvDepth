"""Normalized Innovation Squared (NIS) gating for anomaly detection."""

from __future__ import annotations

import numpy as np
from scipy.stats import chi2


class NISGate:
    """NIS anomaly detector for per-sector Kalman filter residuals.

    NIS_k = r_k^T @ S_k^{-1} @ r_k ~ chi2(dof)
    where r_k = z_k - zhat_{k|k-1} is the innovation,
    S_k = P_{k|k-1} + R is the innovation covariance.
    """

    def __init__(self, alpha: float = 0.01, dof: int = 1):
        """
        Args:
            alpha: significance level (e.g., 0.01 for 99% threshold).
            dof: degrees of freedom (dimension of measurement vector).
        """
        self.threshold = chi2.ppf(1.0 - alpha, dof)

    def __call__(self, rk: float, Sk: float) -> bool:
        """
        Args:
            rk: scalar innovation (measurement - predicted measurement).
            Sk: scalar innovation variance.

        Returns:
            True if NIS > threshold (anomaly detected), False otherwise.
        """
        nis = (rk * rk) / Sk
        return nis > self.threshold

    def nis_value(self, rk: float, Sk: float) -> float:
        """Return the NIS value for logging/analysis."""
        return (rk * rk) / Sk


def calibrate_nis_threshold(rk_history: np.ndarray, Sk_history: np.ndarray,
                            target_exceedance: float = 0.01) -> float:
    """Empirically set NIS threshold from clean-run residuals.

    Args:
        rk_history: array of innovations from clean data.
        Sk_history: array of innovation variances from clean data.
        target_exceedance: desired fraction of exceedances (e.g., 0.01).

    Returns:
        threshold value.
    """
    nis_vals = (rk_history ** 2) / Sk_history
    return np.percentile(nis_vals, 100 * (1 - target_exceedance))