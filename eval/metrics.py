"""Evaluation metrics for adversarial depth navigation."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np


class NavigationMetrics:
    """Track and report navigation-level metrics."""

    def __init__(self):
        self.collisions = 0
        self.safe_stops = 0
        self.goals = 0
        self.clearances: List[float] = []
        self.trial_results: List[Dict] = []

    def record(self,
               collision: bool,
               safe_stop: bool,
               goal: bool,
               min_clearance: float,
               depth_errors: Optional[List[float]] = None,
               detection_tpr: Optional[float] = None,
               detection_fpr: Optional[float] = None,
               latency_ms: float = 0.0):
        """Record metrics for a single trial."""
        self.collisions += int(collision)
        self.safe_stops += int(safe_stop)
        self.goals += int(goal)
        self.clearances.append(min_clearance)
        self.trial_results.append({
            "collision": int(collision),
            "safe_stop": int(safe_stop),
            "goal": int(goal),
            "min_clearance": min_clearance,
            "latency_ms": latency_ms,
            "depth_errors": depth_errors,
            "detection_tpr": detection_tpr,
            "detection_fpr": detection_fpr,
        })

    def summary(self) -> Dict[str, float]:
        n = max(len(self.trial_results), 1)
        return {
            "collision_rate": self.collisions / n,
            "safe_stop_rate": self.safe_stops / n,
            "goal_completion_rate": self.goals / n,
            "mean_clearance": float(np.mean(self.clearances)) if self.clearances else 0.0,
            "min_clearance": float(np.min(self.clearances)) if self.clearances else 0.0,
            "mean_latency_ms": float(np.mean([r["latency_ms"] for r in self.trial_results])) if self.trial_results else 0.0,
        }


class DepthMetrics:
    """Masked depth prediction error metrics."""

    @staticmethod
    def masked_l1(pred: np.ndarray, target: np.ndarray,
                  mask: np.ndarray) -> float:
        """Compute L1 error over a masked region."""
        diff = np.abs(pred - target)[mask]
        return float(np.mean(diff)) if diff.size else 0.0

    @staticmethod
    def rmse(pred: np.ndarray, target: np.ndarray,
             mask: Optional[np.ndarray] = None) -> float:
        """Compute RMSE optionally masked."""
        diff = (pred - target)
        if mask is not None:
            diff = diff[mask]
        return float(np.sqrt(np.mean(diff ** 2))) if diff.size else 0.0


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = (z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denom
    return max(0.0, centre - half), min(1.0, centre + half)