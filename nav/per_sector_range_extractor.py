"""Depth map -> per-sector ranges.

The depth model outputs optical-axis depth ``z``.  We take a robust lower
percentile per sector and convert to **range along the ray** with
``r = z / cos(phi)`` so the KF and planner always see ray ranges.
"""

from __future__ import annotations

import numpy as np

from common.typescommon.shared_data_contracts import Intrinsics, SectorTable


def extract_ranges(
    depth_m: np.ndarray,
    K: Intrinsics,
    sectors: SectorTable,
    roi_rows: tuple[float, float] = (0.35, 0.98),
    pct: float = 10.0,
    min_pixels: int = 20,
    max_range: float = 8.0,
    min_range: float = 0.05,
    convert_to_ray: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(ranges, valid)`` of shape ``(J,)``.

    Invalid sectors get ``NaN`` (never ``0``).  ``pct`` is a percentile, which
    is far more robust than ``min`` against isolated noisy pixels.
    """
    depth = np.asarray(depth_m, dtype=np.float64)
    if depth.ndim != 2:
        raise ValueError("depth_m must be (H, W)")
    H, W = depth.shape
    J = sectors.count
    r0 = int(np.clip(roi_rows[0] * H, 0, H))
    r1 = int(np.clip(roi_rows[1] * H, 0, H))
    if r1 <= r0:
        raise ValueError("roi_rows must define a non-empty band")

    ranges = np.full(J, np.nan, dtype=np.float32)
    valid = np.zeros(J, dtype=bool)

    for j in range(J):
        u0, u1 = sectors.bounds[j]
        u0 = int(np.clip(u0, 0, W))
        u1 = int(np.clip(u1, 0, W))
        if u1 <= u0:
            continue
        patch = depth[r0:r1, u0:u1]
        good = patch[np.isfinite(patch) & (patch > 0)]
        if good.size < min_pixels:
            continue
        z = float(np.percentile(good, pct))
        r = z / np.cos(float(sectors.bearings[j])) if convert_to_ray else z
        if not np.isfinite(r) or r < min_range or r > max_range:
            continue
        ranges[j] = r
        valid[j] = True

    return ranges, valid
