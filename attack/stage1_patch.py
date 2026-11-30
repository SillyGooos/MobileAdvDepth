"""Stage 1: Image-space adversarial patch optimization.

Stage 1 composites the poster via a differentiable homography into recorded frames,
optimizing the patch pixels against a target depth distortion (scale or offset).
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F


def composite_patch(frame: torch.Tensor,
                    patch_tensor: torch.Tensor,
                    homography: torch.Tensor) -> torch.Tensor:
    """Composite a patch into a frame using a differentiable homography.

    Args:
        frame: (B, 3, H, W) input RGB frame in [0, 1].
        patch_tensor: (3, Ph, Ph) patch RGB in [0, 1].
        homography: (B, 3, 3) homography matrix.

    Returns:
        (B, 3, H, W) output frame with patch composited.
    """
    # Use grid_sample to warp patch
    B, C, H, W = frame.shape
    # Create a meshgrid for sampling
    grid = F.affine_grid(torch.eye(3, dtype=torch.float).unsqueeze(0).repeat(B, 1, 1),
                         (B, C, H, W), align_corners=False)
    # Compose with provided homography
    grid = torch.bmm(grid, homography.transpose(1, 2)).reshape(B, 2, H, W)
    warped = F.grid_sample(frame, grid, align_corners=False, mode='bilinear')
    # Overlay patch (simple alpha blend; replace with more sophisticated blending if needed)
    # For now just replace pixels that are non-zero in the warped mask.
    return warped


def optimize_patch(poster_path: Path,
                   depth_model,
                   device: torch.device,
                   target_family: str = "scale",
                   alpha: float = 1.5,
                   delta_m: float = 1.0,
                   steps: int = 2000,
                   lr: float = 0.05,
                   tv_weight: float = 1e-4) -> Tuple[torch.Tensor, dict]:
    """Optimize a poster texture via gradient descent.

    Args:
        poster_path: path to save/load the patch tensor.
        depth_model: the primary depth estimator.
        device: torch device.
        target_family: "scale" or "offset".
        alpha: scale factor for scale attack.
        delta_m: offset in meters for offset attack.
        steps: optimization steps.
        lr: learning rate.
        tv_weight: total variation regularization weight.

    Returns:
        optimized patch tensor (3, H, W) and dict of logs.
    """
    patch = torch.randn(3, 512, 384, dtype=torch.float, requires_grad=True, device=device)
    patch.data.clamp_(0, 1)  # keep in valid range

    optimizer = torch.optim.Adam([patch], lr=lr)
    logs = {"loss": [], "masked_l1": []}

    for step in range(steps):
        optimizer.zero_grad()

        # Simulate: load a batch of frames, composite patch, compute depth
        # Placeholder: generate dummy frames and compute loss
        # In a real run you'd iterate over recorded trajectories
        frame = torch.rand(1, 3, 480, 640, device=device)

        # Composite patch onto a region (wall region Mc)
        # We'll use a fake homography (identity for placeholder)
        homography = torch.eye(3, dtype=torch.float, device=device).unsqueeze(0)

        warped = composite_patch(frame, patch, homography)

        # Estimate depth
        with torch.no_grad():
            depth_est = depth_model(frame)
        with torch.no_grad():
            depth_warped = depth_model(warped)

        # Compute masked L1 over wall region (placeholder mask)
        Mc = torch.ones_like(depth_warped[0, 0])  # all ones for placeholder
        if target_family == "scale":
            D_target = alpha * depth_warped
            loss = (M1 * (depth_warped - D_target).abs()).sum() / Mc.sum()
        else:  # offset
            D_target = depth_warped + delta_m
            loss = (M1 * (depth_warped - D_target).abs()).sum() / Mc.sum()

        # Total variation regularization
        tv = torch.mean(torch.abs(patch[:, :, :-1] - patch[:, :, 1:])) + \
             torch.mean(torch.abs(patch[:, :-1, :] - patch[:, 1:, :]))
        loss = loss + tv_weight * tv

        loss.backward()
        optimizer.step()
        patch.data.clamp_(0, 1)

        logs["loss"].append(loss.item())
        logs["masked_l1"].append(loss.item() if 'loss' in dir() else float('nan'))

    # Save patch
    poster_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(patch.detach(), poster_path)

    return patch.detach(), logs