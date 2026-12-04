"""Scalar per-sector Kalman filter, vectorised over sectors.

State per sector ``j``: the range ``d_j`` to the nearest surface along the
sector bearing ``phi_j``.

    predict:  d-  = d - u * cos(phi_j)        P- = P + Q
    update:   S   = P- + R                    K  = P- / S
              d   = d- + K * r                P  = (1 - K) * P-
              r   = z - d-                    NIS = r^2 / S

No matrix inverses are needed.  ``R`` may be a scalar, a per-sector array, or a
callable ``R(d)`` for range-dependent noise.  ``NaN`` measurements are ignored.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from common.shared_data_contracts import Innovation

Noise = float | np.ndarray | Callable[[np.ndarray], np.ndarray]


def _as_per_sector(value: Noise, d: np.ndarray, J: int) -> np.ndarray:
    if callable(value):
        out = np.asarray(value(d), dtype=np.float64)
    else:
        out = np.asarray(value, dtype=np.float64)
    if out.ndim == 0:
        out = np.full(J, float(out))
    return np.broadcast_to(out, (J,)).astype(np.float64)


class SectorKalmanFilter:
    """One scalar Kalman filter per sector."""

    def __init__(
        self,
        R: Noise,
        Q: Noise,
        d_init: np.ndarray | None = None,
        P_init: np.ndarray | None = None,
        *,
        d_min: float = 0.05,
        init_n0: int = 3,
        n_sectors: int | None = None,
        turn_noise: float = 1.0,
    ) -> None:
        if d_init is not None:
            J = len(d_init)
        elif n_sectors is not None:
            J = int(n_sectors)
        elif isinstance(R, np.ndarray):
            J = int(R.shape[0])
        else:
            raise ValueError("provide d_init, n_sectors, or an array R")
        self.J = J
        self.R_spec = R
        self.Q_spec = Q
        self.d_min = float(d_min)
        self.init_n0 = max(1, int(init_n0))
        # rotation changes the nearest point in a sector by ~d*yaw; inflate P
        self.turn_noise = float(turn_noise)

        self.d = np.full(J, np.nan, dtype=np.float64)
        self.P = np.full(J, np.nan, dtype=np.float64)
        self.initialized = np.zeros(J, dtype=bool)
        if d_init is not None:
            d = np.asarray(d_init, dtype=np.float64)
            self.d[:] = d
            self.initialized = np.isfinite(d)
        if P_init is not None:
            self.P[:] = np.asarray(P_init, dtype=np.float64)
        elif self.initialized.any():
            self.P[self.initialized] = _as_per_sector(R, self.d, J)[self.initialized]

        self._init_samples: list[list[float]] = [[] for _ in range(J)]
        self._phi = np.zeros(J, dtype=np.float64)

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    def _R(self) -> np.ndarray:
        d_for_r = np.where(self.initialized, self.d, 0.0)
        return _as_per_sector(self.R_spec, d_for_r, self.J)

    def _Q(self) -> np.ndarray:
        d_for_q = np.where(self.initialized, self.d, 0.0)
        return _as_per_sector(self.Q_spec, d_for_q, self.J)

    @property
    def d_hat(self) -> np.ndarray:
        out = self.d.copy()
        out[~self.initialized] = np.nan
        return out

    @property
    def sigma(self) -> np.ndarray:
        out = np.sqrt(np.maximum(self.P, 0.0))
        out[~self.initialized] = np.nan
        return out

    # ------------------------------------------------------------------ #
    # filter steps
    # ------------------------------------------------------------------ #
    def predict(self, u: float, phi: np.ndarray, yaw_delta: float = 0.0) -> None:
        """Propagate every sector by the odometric displacement ``u``."""
        phi = np.asarray(phi, dtype=np.float64).reshape(-1)
        if phi.shape[0] != self.J:
            raise ValueError(f"phi has {phi.shape[0]} entries, expected {self.J}")
        self._phi = phi
        if yaw_delta != 0.0:
            self.rotate(yaw_delta)

        if yaw_delta != 0.0 and self.turn_noise > 0.0:
            d_safe = np.nan_to_num(self.d, nan=0.0)
            self.P = self.P + self.turn_noise * (d_safe * float(yaw_delta)) ** 2

        self.d = self.d - float(u) * np.cos(phi)
        self.P = self.P + self._Q()
        clamp = self.initialized & (self.d < self.d_min)
        self.d[clamp] = self.d_min
        # covariance intentionally keeps growing while clamped (uncertainty)

    def rotate(self, yaw_delta: float) -> None:
        """Re-index sectors after a heading change.

        A left turn (positive ``yaw_delta``) moves world features to higher
        (right-hand) sector indices, so the state array shifts right.
        """
        if self.J <= 1:
            return
        width = self._sector_width()
        k = int(round(yaw_delta / width))
        if k == 0:
            return
        self.d = np.roll(self.d, k)
        self.P = np.roll(self.P, k)
        self.initialized = np.roll(self.initialized, k)
        self._init_samples = [
            self._init_samples[i] for i in (np.arange(self.J) - k) % self.J
        ]

    def _sector_width(self) -> float:
        # inferred from the first predict() call; fall back to a safe default
        if self.J > 1 and np.any(self._phi != 0):
            return float(np.mean(np.abs(np.diff(self._phi))))
        return np.deg2rad(45.0)

    def innovate(self, z: np.ndarray, valid: np.ndarray) -> Innovation:
        """Compute innovations against the prior without mutating state."""
        z = np.asarray(z, dtype=np.float64).reshape(-1)
        valid = np.asarray(valid, dtype=bool).reshape(-1) & np.isfinite(z)
        R = self._R()
        use = valid & self.initialized
        r = np.full(self.J, np.nan)
        S = np.full(self.J, np.nan)
        nis = np.full(self.J, np.nan)
        r[use] = z[use] - self.d[use]
        S[use] = self.P[use] + R[use]
        good = use & (S > 0)
        nis[good] = (r[good] ** 2) / S[good]
        return Innovation(r=r, S=S, nis=nis, updated=use.copy(),
                          initialized=self.initialized.copy())

    def update(self, z: np.ndarray, valid: np.ndarray,
               exclude: np.ndarray | None = None) -> Innovation:
        """Apply measurements, optionally excluding flagged sectors."""
        z = np.asarray(z, dtype=np.float64).reshape(-1)
        valid = np.asarray(valid, dtype=bool).reshape(-1) & np.isfinite(z)
        if exclude is not None:
            exclude = np.asarray(exclude, dtype=bool).reshape(-1)
            valid = valid & ~exclude

        innov = self.innovate(z, valid)
        # Only sectors with a prior receive a Kalman update. The warm-up
        # median already incorporates the last sample for new sectors.
        update_mask = valid & self.initialized & np.isfinite(innov.S) & (innov.S > 0)
        prior_variance = self.P[update_mask]
        gain = prior_variance / innov.S[update_mask]
        self.d[update_mask] += gain * innov.r[update_mask]
        self.P[update_mask] = np.maximum((1.0 - gain) * prior_variance, 0.0)

        newly_initialized = np.zeros(self.J, dtype=bool)
        for sector_index in np.flatnonzero(valid & ~self.initialized):
            samples = self._init_samples[sector_index]
            samples.append(float(z[sector_index]))
            if len(samples) >= self.init_n0:
                self.d[sector_index] = float(np.median(samples))
                newly_initialized[sector_index] = True
                samples.clear()

        self.initialized |= newly_initialized
        if np.any(newly_initialized):
            self.P[newly_initialized] = self._R()[newly_initialized] / self.init_n0

        innov.updated = update_mask | newly_initialized
        innov.initialized = self.initialized.copy()
        return innov

    def inflate(self, mask: np.ndarray) -> None:
        """Grow covariance for sectors without an accepted measurement."""
        mask = np.asarray(mask, dtype=bool).reshape(-1)
        mask = mask & self.initialized
        if np.any(mask):
            self.P[mask] = self.P[mask] + self._Q()[mask]

    def reset(self) -> None:
        self.d[:] = np.nan
        self.P[:] = np.nan
        self.initialized[:] = False
        self._init_samples = [[] for _ in range(self.J)]
