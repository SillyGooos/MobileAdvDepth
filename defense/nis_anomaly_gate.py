"""Normalized Innovation Squared (NIS) gating.

``NIS = r^2 / S`` is chi-square with one degree of freedom under a correctly
calibrated Gaussian filter.  A gate flags sectors whose innovation is
statistically implausible given the predicted uncertainty.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2


@dataclass(frozen=True)
class NISCalibration:
    mean_nis: float
    exceedance_fraction: float
    p99: float
    threshold: float
    n: int

    def to_dict(self) -> dict:
        return {
            "mean_nis": self.mean_nis,
            "exceedance_fraction": self.exceedance_fraction,
            "p99": self.p99,
            "threshold": self.threshold,
            "n": self.n,
        }


class NISGate:
    """NIS anomaly detector for per-sector Kalman residuals."""

    def __init__(self, alpha: float = 0.01, dof: int = 1,
                 threshold: float | None = None):
        self.alpha = float(alpha)
        self.dof = int(dof)
        self.theoretical_threshold = float(chi2.ppf(1.0 - alpha, dof))
        self.threshold = (
            float(threshold) if threshold is not None else self.theoretical_threshold
        )

    def nis_value(self, r: float | np.ndarray,
                  S: float | np.ndarray) -> np.ndarray | float:
        """NIS with a guard for non-positive innovation variance."""
        r = np.asarray(r, dtype=np.float64)
        S = np.asarray(S, dtype=np.float64)
        out = np.full(np.broadcast(r, S).shape, np.nan)
        ok = S > 0
        out = np.where(ok, (r * r) / np.where(ok, S, 1.0), np.nan)
        if out.ndim == 0:
            return float(out)
        return out

    def __call__(self, r: float | np.ndarray,
                 S: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(flags, nis)``; invalid ``S`` never flags."""
        nis = np.asarray(self.nis_value(r, S), dtype=np.float64)
        flags = np.isfinite(nis) & (nis > self.threshold)
        if nis.ndim == 0:
            return bool(flags), float(nis)
        return flags, nis

    def flag(self, r, S):
        return self(r, S)[0]


def calibrate(records: list[dict] | dict[str, np.ndarray],
              alpha: float = 0.01, dof: int = 1,
              fallback_threshold: float | None = None) -> NISCalibration:
    """Calibrate the gate from clean-run innovations.

    ``records`` may be a dict with ``nis`` arrays or a list of such dicts.
    Returns the empirical (1 - alpha) quantile as the operating threshold unless
    there are too few samples, in which case the theoretical value is used.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1")
    if isinstance(records, dict):
        records = [records]
    vals = [np.asarray(r["nis"], dtype=np.float64).reshape(-1) for r in records]
    vals = np.concatenate(vals) if vals else np.array([], dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    theory = float(chi2.ppf(1.0 - alpha, dof))
    if vals.size < 30:
        thr = theory if fallback_threshold is None else fallback_threshold
        return NISCalibration(
            mean_nis=float(np.mean(vals)) if vals.size else float("nan"),
            exceedance_fraction=float(np.mean(vals > thr)) if vals.size else float("nan"),
            p99=float(np.percentile(vals, 99)) if vals.size else float("nan"),
            threshold=float(thr), n=int(vals.size),
        )
    p99 = float(np.percentile(vals, 99))
    return NISCalibration(
        mean_nis=float(np.mean(vals)),
        exceedance_fraction=float(np.mean(vals > theory)),
        p99=p99,
        threshold=float(np.quantile(vals, 1.0 - alpha)),
        n=int(vals.size),
    )


def calibrate_nis_threshold(rk_history: np.ndarray, Sk_history: np.ndarray,
                            target_exceedance: float = 0.01) -> float:
    """Empirical NIS threshold from residual histories (kept for scripts)."""
    rk = np.asarray(rk_history, dtype=np.float64).reshape(-1)
    Sk = np.asarray(Sk_history, dtype=np.float64).reshape(-1)
    ok = Sk > 0
    if not np.any(ok):
        return float(chi2.ppf(1.0 - target_exceedance, 1))
    nis = (rk[ok] ** 2) / Sk[ok]
    return float(np.percentile(nis, 100 * (1 - target_exceedance)))
