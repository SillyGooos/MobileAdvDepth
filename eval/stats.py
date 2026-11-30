"""Statistical tools for paired evaluations.

* Wilson intervals live in :mod:`eval.metrics`.
* McNemar's exact test uses SciPy's two-sided binomial test.
* Bootstrap intervals are vectorised and take an explicit seed.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import binomtest


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value from discordant pair counts."""
    n = int(b) + int(c)
    if n == 0:
        return 1.0
    return float(binomtest(int(min(b, c)), n, p=0.5,
                           alternative="two-sided").pvalue)


def mcnemar_from_pairs(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """McNemar test from two aligned boolean outcome vectors."""
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError("paired vectors must have the same shape")
    b_only = int(np.sum(a & ~b))
    c_only = int(np.sum(~a & b))
    return {"b": b_only, "c": c_only, "n": int(a.size),
            "p_value": mcnemar_exact(b_only, c_only)}


def paired_bootstrap_ci(diff: np.ndarray, n_boot: int = 1000,
                        alpha: float = 0.05,
                        seed: int = 42) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean of paired differences."""
    diff = np.asarray(diff, dtype=np.float64).reshape(-1)
    diff = diff[np.isfinite(diff)]
    if diff.size == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(int(n_boot), diff.size))
    means = diff[idx].mean(axis=1)
    return (float(np.percentile(means, 100 * alpha / 2)),
            float(np.percentile(means, 100 * (1 - alpha / 2))))


def bootstrap_ci_mean(data: np.ndarray, n_boot: int = 1000,
                      alpha: float = 0.05,
                      seed: int = 42) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean of i.i.d. samples."""
    return paired_bootstrap_ci(data, n_boot=n_boot, alpha=alpha, seed=seed)


def paired_mean_difference(a: np.ndarray, b: np.ndarray,
                           n_boot: int = 1000, seed: int = 42,
                           alpha: float = 0.05) -> dict[str, float]:
    """Mean paired difference with a bootstrap CI (A - B)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    diff = a - b
    lo, hi = paired_bootstrap_ci(diff, n_boot=n_boot, seed=seed, alpha=alpha)
    return {
        "mean_diff": float(np.mean(diff)) if diff.size else float("nan"),
        "ci_low": lo,
        "ci_high": hi,
        "n": int(diff.size),
    }
