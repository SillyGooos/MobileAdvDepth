"""Temporal and geometric consistency defenses.

1. :class:`WindowedClosingTest` — compares the measured decrease in range over
   a window with the *sum* of odometric travel along the sector bearing
   (proposal Eq. 5).  Detects scale attacks; blind to pure offset attacks.
2. :class:`GroundPlaneCheck` — analytic floor depth from camera intrinsics.
   Detects attacks that corrupt the floor, not just the wall.

Both emit a per-sector / per-frame boolean flag consumed by the shared
response policy.
"""

from __future__ import annotations

from collections import deque

import numpy as np
from scipy.stats import chi2

from common.shared_data_contracts import Intrinsics


# --------------------------------------------------------------------------- #
# Windowed closing test
# --------------------------------------------------------------------------- #
class WindowedClosingTest:
    """Per-sector windowed consistency of depth decrease vs. odometry.

    For a window of ``m`` steps::

        e       = (z_old - z_new) - (s_new - s_old)
        sigma2  = 2 R + sum_i Q_i
        flag    = e^2 / sigma2 > tau          (tau = chi2.ppf(0.99, 1))

    ``s`` is cumulative odometric travel projected on the sector bearing,
    ``s_j += u * cos(phi_j)``.
    """

    def __init__(self, m: int = 5, R: float = 0.04, Q: float = 0.01,
                 tau: float | None = None, n_sectors: int | None = None,
                 reset_on_turn_rad: float = 0.15) -> None:
        self.m = max(2, int(m))
        self.R = R
        self.Q = Q
        self.tau = float(tau) if tau is not None else float(chi2.ppf(0.99, 1))
        self.reset_on_turn_rad = float(reset_on_turn_rad)
        self._J = int(n_sectors) if n_sectors is not None else None
        self._hist: list[deque] = []
        self._s = np.zeros(0)
        self._yaw_history: deque[float] = deque(maxlen=self.m + 1)

    # ------------------------------------------------------------------ #
    def _ensure(self, J: int) -> None:
        if self._J == J and len(self._hist) == J:
            return
        self._J = J
        self._hist = [deque(maxlen=self.m + 1) for _ in range(J)]
        self._s = np.zeros(J, dtype=np.float64)
        self._yaw_history.clear()

    def reset(self) -> None:
        if self._J is not None:
            self._hist = [deque(maxlen=self.m + 1) for _ in range(self._J)]
            self._s = np.zeros(self._J, dtype=np.float64)
        self._yaw_history.clear()

    # ------------------------------------------------------------------ #
    def update(self, ranges: np.ndarray, valid: np.ndarray, u: float,
               phi: np.ndarray, yaw: float | None = None) -> np.ndarray:
        """Advance one step and return one flag per sector."""
        return self.score_step(ranges, valid, u, phi, yaw=yaw) > self.tau

    def score_step(self, ranges: np.ndarray, valid: np.ndarray, u: float,
                   phi: np.ndarray, yaw: float | None = None) -> np.ndarray:
        """Advance the window and return per-sector normalized errors.

        Ranges and travel are in metres, and bearings and yaw are in radians.
        Sectors with an incomplete window or invalid variance return NaN.
        """
        z = np.asarray(ranges, dtype=np.float64).reshape(-1)
        valid = np.asarray(valid, dtype=bool).reshape(-1) & np.isfinite(z)
        phi = np.asarray(phi, dtype=np.float64).reshape(-1)
        J = z.shape[0]
        self._ensure(J)

        if yaw is not None:
            if self._yaw_history:
                previous_yaw = self._yaw_history[-1]
                yaw_delta = (yaw - previous_yaw + np.pi) % (2.0 * np.pi) - np.pi
                yaw = previous_yaw + yaw_delta
            self._yaw_history.append(yaw)
            if max(self._yaw_history) - min(self._yaw_history) > self.reset_on_turn_rad:
                # The same sector may see a different surface across this turn.
                for history in self._hist:
                    history.clear()
                self._yaw_history.clear()
                self._yaw_history.append(yaw)
        else:
            self._yaw_history.clear()

        travel = float(u) * np.cos(phi)  # (J,)
        self._s = self._s + travel
        scores = np.full(J, np.nan)
        R = np.broadcast_to(np.asarray(self.R, dtype=np.float64), (J,))
        Q = np.broadcast_to(np.asarray(self.Q, dtype=np.float64), (J,))

        for j in range(J):
            if not valid[j]:
                self._hist[j].clear()
                continue
            self._hist[j].append((float(self._s[j]), float(z[j])))
            if len(self._hist[j]) < self.m + 1:
                continue
            hist = list(self._hist[j])
            # Use disjoint groups so even the shortest window compares distinct times.
            endpoint_sample_count = min(3, len(hist) // 2)
            old = hist[:endpoint_sample_count]
            new = hist[-endpoint_sample_count:]
            z_old = float(np.median([h[1] for h in old]))
            s_old = float(np.median([h[0] for h in old]))
            z_new = float(np.median([h[1] for h in new]))
            s_new = float(np.median([h[0] for h in new]))
            e = (z_old - z_new) - (s_new - s_old)
            sigma2 = 2.0 * float(R[j]) + self.m * float(Q[j])
            if sigma2 > 0:
                scores[j] = (e * e) / sigma2
        return scores

    # Convenience for one-off scalar checks / tests ---------------------- #
    @staticmethod
    def closing_error(z_old: float, z_new: float,
                      s_old: float, s_new: float) -> float:
        return (z_old - z_new) - (s_new - s_old)

    def flag_scalar(self, z_old: float, z_new: float, s_old: float,
                    s_new: float, sigma2: float | None = None) -> bool:
        if sigma2 is None:
            sigma2 = 2.0 * float(self.R) + self.m * float(self.Q)
        e = self.closing_error(z_old, z_new, s_old, s_new)
        return bool(sigma2 > 0 and (e * e) / sigma2 > self.tau)


# --------------------------------------------------------------------------- #
# Ground-plane check
# --------------------------------------------------------------------------- #
class GroundPlaneCheck:
    """Absolute geometry check using the analytic floor depth.

    For a level camera at height ``h`` the optical-axis depth of the floor at
    image row ``v`` is ``z_gp(v) = fy * h / (v - cy)``.  All floor pixels are
    sampled (not a centre column), restricted to rows with ``z_gp <= z_far``.
    """

    def __init__(self, camera_height_m: float = 0.7,
                 intrinsics: Intrinsics | None = None,
                 focal_length_fy: float | None = None,
                 principal_point_cy: float | None = None,
                 threshold: float = 0.2, z_far: float = 5.0,
                 min_pixels: int = 200) -> None:
        self.h = float(camera_height_m)
        self.K = intrinsics
        self.fy = float(focal_length_fy) if focal_length_fy is not None else None
        self.cy = float(principal_point_cy) if principal_point_cy is not None else None
        self.threshold = float(threshold)
        self.z_far = float(z_far)
        self.min_pixels = int(min_pixels)

    def _params(self, H: int, W: int) -> tuple[float, float]:
        fy = self.fy if self.fy is not None else (
            self.K.fy if self.K is not None else W / 2.0
        )
        cy = self.cy if self.cy is not None else (
            self.K.cy if self.K is not None else H / 2.0
        )
        return float(fy), float(cy)

    def score(self, depth: np.ndarray) -> float:
        """Median relative floor-depth error, or ``NaN`` if too few pixels."""
        depth = np.asarray(depth, dtype=np.float64)
        H, W = depth.shape
        fy, cy = self._params(H, W)
        if self.h <= 0 or fy <= 0:
            return float("nan")
        v0 = int(np.ceil(cy + fy * self.h / self.z_far))
        v0 = max(0, min(H - 1, v0))
        v = np.arange(v0, H, dtype=np.float64)[:, None]
        if v.size == 0:
            return float("nan")
        z_gp = fy * self.h / np.maximum(v - cy, 1e-6)
        pred = depth[v0:H, :]
        ok = np.isfinite(pred) & (pred > 0) & np.isfinite(z_gp) & (z_gp > 0)
        ok &= z_gp <= self.z_far * 1.5
        if int(ok.sum()) < self.min_pixels:
            return float("nan")
        rel = np.abs(pred[ok] - np.broadcast_to(z_gp, pred.shape)[ok]) / \
            np.broadcast_to(z_gp, pred.shape)[ok]
        return float(np.median(rel))

    def __call__(self, depth: np.ndarray) -> bool:
        s = self.score(depth)
        return bool(np.isfinite(s) and s > self.threshold)

    def flag(self, depth: np.ndarray) -> bool:
        return self(depth)
