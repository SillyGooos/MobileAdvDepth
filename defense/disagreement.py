"""Depth-model disagreement detector (stretch).

Compares two metric depth models on the *same* sector.  The discrepancy is
scale-aware and dimensionless::

    delta = |d1 - d2| / max(d1, d2, eps)

The old implementation divided by a constant ``scale``, which is not a
relative measure.  A threshold is calibrated on clean frames.
"""

from __future__ import annotations

import numpy as np


def sector_range_discrepancy(d1, d2, eps: float = 1e-6):
    """Relative discrepancy between two range estimates (dimensionless)."""
    d1 = np.asarray(d1, dtype=np.float64)
    d2 = np.asarray(d2, dtype=np.float64)
    denom = np.maximum(np.maximum(d1, d2), eps)
    out = np.abs(d1 - d2) / denom
    if out.ndim == 0:
        return float(out)
    return out


def disagreement_flag(d1, d2, threshold: float = 0.3, eps: float = 1e-6):
    """Flag where the two models disagree by more than ``threshold``."""
    out = sector_range_discrepancy(d1, d2, eps=eps) > threshold
    if np.ndim(out) == 0:
        return bool(out)
    return out


class DisagreementDetector:
    def __init__(self, threshold: float = 0.3, eps: float = 1e-6) -> None:
        self.threshold = float(threshold)
        self.eps = float(eps)

    def discrepancy(self, d1, d2):
        return sector_range_discrepancy(d1, d2, self.eps)

    def __call__(self, d1, d2):
        out = self.discrepancy(d1, d2) > self.threshold
        return bool(out) if np.ndim(out) == 0 else out

    def flag(self, d1, d2):
        return self(d1, d2)

    def calibrate(self, clean_pairs: list[tuple[np.ndarray, np.ndarray]],
                  quantile: float = 0.99) -> float:
        vals = []
        for d1, d2 in clean_pairs:
            v = np.asarray(self.discrepancy(d1, d2), dtype=np.float64).reshape(-1)
            vals.append(v[np.isfinite(v)])
        if not vals:
            return self.threshold
        allv = np.concatenate(vals)
        if allv.size:
            self.threshold = float(np.quantile(allv, quantile))
        return self.threshold
