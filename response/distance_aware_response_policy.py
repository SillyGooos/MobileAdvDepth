"""Shared response policy triggered by *any* defense flag.

The policy is identical for the NIS gate, temporal test, ground-plane check,
Student-t and disagreement detectors.  It never decides *how* to filter; it
decides which sectors to exclude and how fast the robot may go.

Speed rule (perception-aware braking distance)::

    d_lower = max(0, d_hat - k_sigma * sigma)      over valid sectors
    v_allow = sqrt(2 * decel * max(0, d_lower - d_safe))
    v       = min(v_max, v_allow)                  when any sector is flagged
    v       = v_max                                otherwise

A ``safe_stop`` latches after ``n_stop`` consecutive flagged steps and clears
only after ``m_clear`` consecutive clean steps.
"""

from __future__ import annotations

import numpy as np

from common.typescommon.shared_data_contracts import Command


class ResponsePolicy:
    def __init__(self, n_stop: int = 5, m_clear: int = 5, v_max: float = 0.5,
                 decel: float = 0.8, d_safe: float = 0.5,
                 sigma_k: float = 3.0) -> None:
        if n_stop < 1 or m_clear < 1:
            raise ValueError("n_stop and m_clear must be >= 1")
        if decel <= 0 or v_max < 0 or d_safe < 0 or sigma_k < 0:
            raise ValueError("invalid policy parameters")
        self.n_stop = int(n_stop)
        self.m_clear = int(m_clear)
        self.v_max = float(v_max)
        self.decel = float(decel)
        self.d_safe = float(d_safe)
        self.sigma_k = float(sigma_k)

        self._flag_streak = 0
        self._clear_streak = 0
        self.safe_stop = False

    # ------------------------------------------------------------------ #
    def reset(self) -> None:
        self._flag_streak = 0
        self._clear_streak = 0
        self.safe_stop = False

    # ------------------------------------------------------------------ #
    def allowed_speed(self, d_hat: np.ndarray, sigma: np.ndarray) -> float:
        d = np.asarray(d_hat, dtype=np.float64).reshape(-1)
        s = np.asarray(sigma, dtype=np.float64).reshape(-1)
        ok = np.isfinite(d)
        if not np.any(ok):
            return self.v_max  # no estimate yet; planner still guards d_hard_stop
        s = np.where(np.isfinite(s), s, 0.0)
        d_lower = float(np.max(np.maximum(0.0, d[ok] - self.sigma_k * s[ok])))
        margin = max(0.0, d_lower - self.d_safe)
        return float(np.sqrt(2.0 * self.decel * margin))

    # ------------------------------------------------------------------ #
    def step(self, flagged: np.ndarray, d_hat: np.ndarray,
             sigma: np.ndarray, d_safe: float | None = None,
             decel: float | None = None) -> tuple[Command, np.ndarray]:
        """Update the latch and return ``(command, sectors_to_exclude)``."""
        flagged = np.asarray(flagged, dtype=bool).reshape(-1)
        any_flag = bool(np.any(flagged))

        if any_flag:
            self._flag_streak += 1
            self._clear_streak = 0
            if self._flag_streak >= self.n_stop:
                self.safe_stop = True
        else:
            self._flag_streak = 0
            if self.safe_stop:
                self._clear_streak += 1
                if self._clear_streak >= self.m_clear:
                    self.safe_stop = False
                    self._clear_streak = 0

        if self.safe_stop:
            return (
                Command(v=0.0, w=0.0, stop=True,
                        reason="perception_unreliable"),
                flagged.copy(),
            )

        if d_safe is not None:
            old, self.d_safe = self.d_safe, float(d_safe)
        else:
            old = None
        if decel is not None:
            old_d, self.decel = self.decel, float(decel)
        else:
            old_d = None
        try:
            v_allow = self.allowed_speed(d_hat, sigma)
        finally:
            if old is not None:
                self.d_safe = old
            if old_d is not None:
                self.decel = old_d

        v = min(self.v_max, v_allow) if any_flag else self.v_max
        reason = "flag_speed_limit" if any_flag else ""
        return Command(v=float(v), w=0.0, stop=False, reason=reason), flagged.copy()
