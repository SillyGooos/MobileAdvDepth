"""Statistical tools for paired evaluations."""

from __future__ import annotations

import numpy as np
from scipy.stats import binomtest


def mcnemar_exact(b: int, c: int) -> float:
    """Exact McNemar test p-value.

    Args:
        b: number of pairs where condition A passed and B failed.
        c: number of pairs where condition A failed and B passed.

    Returns:
        two-sided p-value.
    """
    n = b + c
    if n == 0:
        return 1.0
    p = min(b, c) / n
    # Use exact binomial test with p=0.5
    # binomtest returns the p-value for a one-sided test; we double it for two-sided.
    # However scipy's binomtest is already two-sided by default.
    result = binomtest(min(b, c), n, p=0.5)
    return float(result.pvalue)


def paired_bootstrap_ci(diff: np.ndarray, n_boot: int = 1000,
                         alpha: float = 0.05) -> tuple[float, float]:
    """Paired bootstrap confidence interval for the mean difference.

    Args:
        diff: array of differences (A - B).
        n_boot: number of bootstrap samples.
        alpha: significance level.

    Returns:
        (lower, upper) confidence interval.
    """
    diff = np.asarray(diff)
    if diff.size == 0:
        return 0.0, 0.0
    boot_means = []
    rng = np.random.default_rng(42)
    for _ in range(n_boot):
        sample = rng.choice(diff, size=len(diff), replace=True)
        boot_means.append(np.mean(sample))
    boot_means = np.array(boot_means)
    return float(np.percentile(boot_means, 100 * alpha / 2)), float(
        np.percentile(boot_means, 100 * (1 - alpha / 2)))