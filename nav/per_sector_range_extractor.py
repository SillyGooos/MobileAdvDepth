"""Depth map -> per-sector ranges.

The depth model outputs optical-axis depth ``z``.  We take a robust lower
percentile per sector and convert to **range along the ray** with
``r = z / cos(phi)`` so the KF and planner always see ray ranges.
"""

from __future__ import annotations

import numpy as np

from common.shared_data_contracts import Intrinsics, SectorTable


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
    *,
    camera_height_m: float | None = None,
    floor_clearance_m: float = 0.04,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-sector ray ranges in metres and a corresponding validity mask.

    Depth is optical-axis depth in metres. Invalid sectors get NaN. The lower
    percentile is more robust than the minimum against isolated noisy pixels.
    With camera_height_m, assume a level camera and discard points at or below
    floor_clearance_m above the ground. The intrinsics must match the image.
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

    depth_roi = depth[r0:r1]
    usable_pixels = np.isfinite(depth_roi) & (depth_roi > 0)
    if camera_height_m is not None:
        if (not np.isfinite(camera_height_m) or not np.isfinite(floor_clearance_m)
                or not 0 <= floor_clearance_m < camera_height_m):
            raise ValueError("floor clearance must be nonnegative and below camera height")
        if (H, W) != (K.height, K.width) or not np.isfinite(K.fy) or K.fy <= 0 or not np.isfinite(K.cy):
            raise ValueError("floor masking requires matching, valid camera intrinsics")
        # Below the horizon, rays hit the clearance plane at a finite depth.
        # Multiply only valid measurements to avoid inf * 0 at the horizon.
        row_slope = ((K.cy - np.arange(r0, r1)) / K.fy)[:, None]
        height_m = camera_height_m + row_slope * np.where(usable_pixels, depth_roi, 0.0)
        usable_pixels &= height_m > floor_clearance_m

    ranges = np.full(J, np.nan, dtype=np.float32)
    valid = np.zeros(J, dtype=bool)

    for j in range(J):
        u0, u1 = sectors.bounds[j]
        u0 = int(np.clip(u0, 0, W))
        u1 = int(np.clip(u1, 0, W))
        if u1 <= u0:
            continue
        patch = depth_roi[:, u0:u1]
        good = patch[usable_pixels[:, u0:u1]]
        if good.size < min_pixels:
            continue
        z = float(np.percentile(good, pct))
        r = z / np.cos(float(sectors.bearings[j])) if convert_to_ray else z
        if not np.isfinite(r) or r < min_range or r > max_range:
            continue
        ranges[j] = r
        valid[j] = True

    return ranges, valid
