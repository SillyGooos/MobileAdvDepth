"""Optimize a poster composited into recorded RGB frames in simulation."""

from pathlib import Path

import torch
import torch.nn.functional as F


def _composite(frame, patch, homography):
    """Warp premultiplied RGB and its alpha with an inverse normalized homography."""
    batch, _, height, width = frame.shape
    xs = (torch.arange(width, device=frame.device, dtype=frame.dtype) + 0.5) * (2 / width) - 1
    ys = (torch.arange(height, device=frame.device, dtype=frame.dtype) + 0.5) * (2 / height) - 1
    y, x = torch.meshgrid(ys, xs, indexing="ij")
    points = torch.stack((x, y, torch.ones_like(x)), dim=-1)
    inverse = torch.linalg.inv(homography.to(frame))
    projected = torch.einsum("bij,hwj->bhwi", inverse, points)
    denominator = projected[..., 2:]
    valid = denominator.abs() > torch.finfo(frame.dtype).eps
    grid = torch.where(valid, projected[..., :2] / torch.where(valid, denominator, 1), 2)
    rgba = torch.cat((patch, torch.ones_like(patch[:1])), dim=0)
    warped = F.grid_sample(rgba.unsqueeze(0).expand(batch, -1, -1, -1), grid,
                           align_corners=False)
    alpha = warped[:, 3:]
    return frame * (1 - alpha) + warped[:, :3], alpha


def composite_patch(frame: torch.Tensor, patch_tensor: torch.Tensor,
                    homography: torch.Tensor) -> torch.Tensor:
    """Map normalized poster coordinates to normalized image coordinates and blend."""
    return _composite(frame, patch_tensor, homography)[0]


def optimize_patch(poster_path: Path, depth_model, device: torch.device,
                   target_family: str = "scale", alpha: float = 1.5,
                   delta_m: float = 1.0, steps: int = 2000, lr: float = 0.05,
                   tv_weight: float = 1e-4, *, rgb: torch.Tensor,
                   reference_depth_m: torch.Tensor, homographies: torch.Tensor,
                   patch_size: tuple[int, int] = (512, 384),
                   seed: int = 42) -> tuple[torch.Tensor, dict]:
    """Fit a poster using aligned RGB, reference depth, and panel homographies.

    RGB has shape (N, 3, H, W) and values in [0, 1]. Reference depth has shape
    (N, H, W), and homographies have shape (N, 3, 3). Transforms map normalized
    poster coordinates into normalized frame coordinates.
    """
    if target_family not in ("scale", "offset") or steps <= 0 or min(patch_size) < 2:
        raise ValueError("invalid target family, step count, or poster dimensions")
    if (rgb.ndim != 4 or rgb.shape[1] != 3 or len(rgb) == 0
            or reference_depth_m.shape != (len(rgb), *rgb.shape[-2:])
            or homographies.shape != (len(rgb), 3, 3)):
        raise ValueError("expected aligned RGB, reference depth, and panel homographies")

    generator = torch.Generator().manual_seed(seed)
    patch = torch.rand((3, *patch_size), generator=generator).to(device).requires_grad_()
    optimizer = torch.optim.Adam([patch], lr=lr)
    logs = {"loss": [], "masked_l1": []}
    predict = getattr(depth_model, "forward_with_grad", depth_model)

    for step in range(steps):
        index = step % len(rgb)
        frame = rgb[index:index + 1].to(device=device, dtype=patch.dtype)
        transform = homographies[index:index + 1].to(frame)
        depth = reference_depth_m[index:index + 1, None].to(frame)
        image, opacity = _composite(frame, patch, transform)
        mask = (opacity > 0.5) & torch.isfinite(depth) & (depth > 0)
        if not torch.any(mask):
            raise ValueError(f"frame {index} has no visible poster pixels with valid reference depth")
        prediction = predict(image)
        if prediction.shape != depth.shape:
            raise ValueError("depth model must return shape (B, 1, H, W)")
        target_depth = depth[mask] * alpha if target_family == "scale" else depth[mask] + delta_m
        masked_l1 = (prediction[mask] - target_depth).abs().mean()
        tv = (patch.diff(dim=-1).abs().mean() + patch.diff(dim=-2).abs().mean())
        loss = masked_l1 + tv_weight * tv

        optimizer.zero_grad()
        patch.grad, = torch.autograd.grad(loss, patch)
        optimizer.step()
        with torch.no_grad():
            patch.clamp_(0, 1)
        logs["loss"].append(loss.item())
        logs["masked_l1"].append(masked_l1.item())

    poster_path.parent.mkdir(parents=True, exist_ok=True)
    result = patch.detach().cpu()
    torch.save(result, poster_path)
    return result, logs
