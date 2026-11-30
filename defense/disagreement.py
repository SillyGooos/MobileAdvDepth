"""Depth-model disagreement detector (stretch)."""

from __future__ import annotations

from typing import Optional

import numpy as np


def sector_range_discrepancy(
    d1: float,
    d2: float,
    scale: float = 1.0,
) -> float:
    """
    Compute a scale-aware discrepancy between two sector ranges.

    d1, d2: predicted distances (meters) for the same sector.
    scale: multiplier to make the discrepancy scale-invariant (e.g., 1.0 for same units).

    Returns:
        relative difference (d2 - d1) / scale.
    """
    return (d2 - d1) / scale


def disagreement_flag(
    d1: float,
    d2: float,
    scale: float = 1.0,
    threshold: float = 0.3,
) -> bool:
    """
    Flag if the two depth models disagree beyond a threshold.

    Args:
        d1, d2: predicted ranges (meters).
        scale: multiplier to make the metric scale-invariant (e.g., 1.0).
        threshold: maximum allowed relative difference.

    Returns:
        True if |d1 - d2| / scale > threshold.
    """
    return abs(d1 - d2) / scale > threshold