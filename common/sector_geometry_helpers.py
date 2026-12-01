"""Pure-NumPy geometry helpers.

Conventions
-----------
* Camera frame: ``x`` right, ``y`` down, ``z`` forward (optical axis).
* Robot/world frame: ``x`` forward at ``theta = 0``, ``y`` left, ``theta``
  counter-clockwise.  A sector bearing ``phi > 0`` points to the **right**, so
  its world direction is ``theta - phi``.
* "Depth" from a model is the optical-axis coordinate ``z``; the range along a
  ray is ``r = z / cos(phi)``.
"""

from __future__ import annotations

import numpy as np

from .types.shared_data_contracts import Intrinsics, Pose


# --------------------------------------------------------------------------- #
# Sector layout
# --------------------------------------------------------------------------- #
def sector_bounds(J: int, hfov: float, width: int, overlap: float = 0.0) -> np.ndarray:
    """Return ``(J, 2)`` integer pixel-column bounds ``[u0, u1)``.

    Sectors tile the full image width.  ``overlap`` is a fraction of a sector
    width added on each side (used by the range extractor to avoid hard edges).
    """
    if J <= 0:
        raise ValueError("J must be positive")
    edges = np.linspace(0, width, J + 1)
    pad = overlap * (width / J)
    out = np.empty((J, 2), dtype=np.int64)
    for j in range(J):
        u0 = int(np.floor(edges[j] - pad))
        u1 = int(np.ceil(edges[j + 1] + pad))
        out[j] = (max(0, u0), min(width, u1))
    return out


def sector_bearings(J: int, hfov: float, width: int) -> np.ndarray:
    """Return ``(J,)`` sector-centre bearings in radians (positive = right)."""
    bounds = sector_bounds(J, hfov, width)
    centres = 0.5 * (bounds[:, 0] + bounds[:, 1])
    cx = (width - 1) / 2.0
    # atan2(u - cx, fx) with fx derived from the horizontal FOV.
    fx = (width / 2.0) / np.tan(hfov / 2.0)
    return np.arctan2(centres - cx, fx).astype(np.float64)


def make_sector_table(J: int, hfov: float, width: int, overlap: float = 0.0):
    from .types.shared_data_contracts import SectorTable

    return SectorTable(
        bounds=sector_bounds(J, hfov, width, overlap),
        bearings=sector_bearings(J, hfov, width),
        width_px=width,
    )


# --------------------------------------------------------------------------- #
# Rays and planes
# --------------------------------------------------------------------------- #
def pixel_to_ray(u: float, v: float, K: Intrinsics) -> np.ndarray:
    """Unit ray in the camera frame through pixel ``(u, v)``."""
    ray = np.array(
        [(u - K.cx) / K.fx, (v - K.cy) / K.fy, 1.0], dtype=np.float64
    )
    return ray / np.linalg.norm(ray)


def camera_to_world_dir(ray_cam: np.ndarray, theta: float) -> np.ndarray:
    """Rotate a camera-frame direction into world coordinates.

    Camera ``x`` (right) maps to world direction ``-sin(theta)`` on the
    horizontal plane and camera ``z`` (forward) to ``cos(theta)``.
    """
    xc, yc, zc = ray_cam
    # camera -> body: body_x = z, body_y = -x, body_z = -y
    bx, by, bz = zc, -xc, -yc
    c, s = np.cos(theta), np.sin(theta)
    return np.array([c * bx - s * by, s * bx + c * by, bz], dtype=np.float64)


def wall_plane_depth(pose: Pose, K: Intrinsics, wall_x: float) -> np.ndarray:
    """Analytic **optical-axis depth** of a vertical plane ``x = wall_x``.

    Returns ``(H, W)`` in metres; non-positive/invalid rays are ``NaN``.  Used
    to build the wall-only attack mask without semantic labels.
    """
    H, W = K.height, K.width
    u = np.arange(W, dtype=np.float64)[None, :]
    v = np.arange(H, dtype=np.float64)[:, None]
    xc = (u - K.cx) / K.fx
    yc = (v - K.cy) / K.fy
    c, s = np.cos(pose.theta), np.sin(pose.theta)
    # forward component is 1 for this unnormalised ray, so t is optical depth
    dx = c - s * xc
    dy = s + c * xc
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (wall_x - pose.x) / dx
    depth = np.where((t > 0) & np.isfinite(t), t, np.nan)
    # rays whose y component points away from a finite plane are irrelevant
    return depth.astype(np.float64)


# --------------------------------------------------------------------------- #
# Homographies
# --------------------------------------------------------------------------- #
def homography_from_corners(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Batched 4-point DLT: ``(B, 4, 2) -> (B, 4, 2)`` gives ``(B, 3, 3)``.

    Uses ``h33 = 1`` so a single 8x8 linear solve per batch item is enough.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    single = src.ndim == 2
    if single:
        src, dst = src[None], dst[None]
    if src.shape != dst.shape or src.shape[1] != 4:
        raise ValueError("src/dst must both be (B, 4, 2)")
    B = src.shape[0]
    A = np.zeros((B, 8, 8), dtype=np.float64)
    b = np.zeros((B, 8), dtype=np.float64)
    for i in range(4):
        x, y = src[:, i, 0], src[:, i, 1]
        u, v = dst[:, i, 0], dst[:, i, 1]
        A[:, 2 * i] = np.stack([x, y, np.ones(B), np.zeros(B), np.zeros(B),
                                np.zeros(B), -u * x, -u * y], axis=1)
        A[:, 2 * i + 1] = np.stack([np.zeros(B), np.zeros(B), np.zeros(B), x, y,
                                    np.ones(B), -v * x, -v * y], axis=1)
        b[:, 2 * i] = u
        b[:, 2 * i + 1] = v
    h = np.linalg.solve(A, b[..., None])[..., 0]
    Hm = np.concatenate([h, np.ones((B, 1))], axis=1).reshape(B, 3, 3)
    return Hm[0] if single else Hm


def invert_homography(H: np.ndarray) -> np.ndarray:
    """Batched inverse of ``(B, 3, 3)`` (or a single matrix)."""
    H = np.asarray(H, dtype=np.float64)
    if H.ndim == 2:
        return np.linalg.inv(H)
    return np.linalg.inv(H)


def project_points(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply ``(B, 3, 3)`` homographies to ``(B, N, 2)`` (or single) points."""
    H = np.asarray(H, dtype=np.float64)
    pts = np.asarray(pts, dtype=np.float64)
    single = H.ndim == 2 and pts.ndim == 2
    if H.ndim == 2:
        H = H[None]
    if pts.ndim == 2:
        pts = pts[None]
    if H.shape[0] == 1 and pts.shape[0] > 1:
        H = np.repeat(H, pts.shape[0], axis=0)
    ones = np.ones((*pts.shape[:2], 1), dtype=np.float64)
    hom = np.concatenate([pts, ones], axis=2)  # (B, N, 3)
    out = np.einsum("bij,bnj->bni", H, hom)
    out = out[..., :2] / out[..., 2:3]
    return out[0] if single else out


def homography_from_quad_corners(
    poster_corners: np.ndarray, image_quad: np.ndarray
) -> np.ndarray:
    """Convenience alias: poster corners -> image quad (both ``(B,4,2)``)."""
    return homography_from_corners(poster_corners, image_quad)
