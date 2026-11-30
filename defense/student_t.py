"""Student-t robust likelihood for heavy-tailed observation noise.

Iteratively reweighted least squares (IRLS) form::

    w_k    = (nu + 1) / (nu + r_k^2 / S_k)
    R_eff  = R / w_k

A measurement is flagged when ``w_k < w_min``.  :meth:`update_robust` can be
used in place of the Gaussian KF update so that large residuals are
down-weighted instead of trusted.
"""

from __future__ import annotations

import numpy as np


class StudentTDefense:
    def __init__(self, nu: float = 4.0, w_min: float = 0.2) -> None:
        if nu <= 0:
            raise ValueError("nu must be > 0")
        self.nu = float(nu)
        self.w_min = float(w_min)

    def weight(self, rk: float | np.ndarray,
               Sk: float | np.ndarray) -> np.ndarray | float:
        rk = np.asarray(rk, dtype=np.float64)
        Sk = np.asarray(Sk, dtype=np.float64)
        safe = np.where(Sk > 0, Sk, 1.0)
        w = (self.nu + 1.0) / (self.nu + (rk * rk) / safe)
        if w.ndim == 0:
            return float(w)
        return w

    def __call__(self, rk, Sk):
        w = self.weight(rk, Sk)
        out = np.asarray(w) < self.w_min
        return bool(out) if out.ndim == 0 else out

    def flag(self, rk, Sk):
        return self(rk, Sk)

    def effective_R(self, rk, Sk, R):
        w = np.asarray(self.weight(rk, Sk), dtype=np.float64)
        return np.asarray(R, dtype=np.float64) / np.maximum(w, 1e-8)

    # ------------------------------------------------------------------ #
    def update_robust(self, z: float, d: float, P: float, R: float,
                      iterations: int = 2) -> tuple[float, float, float, bool]:
        """Scalar IRLS update.  Returns ``(d, P, weight, flagged)``."""
        d = float(d)
        P = float(P)
        R_eff = float(R)
        w = 1.0
        r = 0.0
        S = P + R_eff
        for _ in range(max(1, iterations)):
            S = P + R_eff
            if S <= 0:
                break
            r = float(z) - d
            K = P / S
            d = d + K * r
            P = max(0.0, (1.0 - K) * P)
            w = float(self.weight(r, S))
            R_eff = float(R) / max(w, 1e-8)
        return d, P, w, bool(w < self.w_min)
