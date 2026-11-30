"""Student-t robust estimation for heavy-tailed observation noise.

Replaces Gaussian likelihood with a Student-t to down-weight large residuals.
Iteratively reweighted form:
    R_eff = R / w_k,  w_k = (nu + 1) / (nu + rk^2 / Sk)
A step is flagged when w_k < w_min.
"""

from __future__ import annotations

import numpy as np


class StudentTDefense:
    def __init__(self, nu: float = 4.0, w_min: float = 0.2):
        """
        Args:
            nu: degrees of freedom (smaller = heavier tails).
            w_min: weight threshold below which step is flagged.
        """
        self.nu = nu
        self.w_min = w_min

    def __call__(self, rk: float, Sk: float) -> bool:
        w = (self.nu + 1.0) / (self.nu + (rk * rk) / Sk)
        return w < self.w_min

    def weight(self, rk: float, Sk: float) -> float:
        return (self.nu + 1.0) / (self.nu + (rk * rk) / Sk)

    def effective_R(self, rk: float, Sk: float, R: float) -> float:
        return R / max(self.weight(rk, Sk), 1e-8)
