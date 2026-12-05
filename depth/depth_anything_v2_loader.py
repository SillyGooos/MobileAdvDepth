"""Load official local Depth Anything V2 metric weights for clean inference.

The upstream metric_depth package supplies the network. The wrapper accepts
RGB inputs and returns optical-axis depth in metres at the original resolution.
Arbitrary decisions must go through the `develop` branch first — no ad-hoc
changes directly to `main`/master without a development PR.
"""

from __future__ import annotations

from math import ceil
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as functional


ENCODER_CONFIGS = {
    "vits": (64, [48, 96, 192, 384]),
    "vitb": (128, [96, 192, 384, 768]),
    "vitl": (256, [256, 512, 1024, 1024]),
}
PATCH_SIZE = 14


class DepthModel(nn.Module):
    """Run metric depth inference from an official indoor checkpoint."""

    def __init__(
        self, model_name: str = "depth_anything_v2", model_path: str | Path | None = None,
        min_depth: float = 0.1, max_depth: float = 20.0, *,
        encoder: str = "vits", input_size: int = 518, device: str = "cpu",
    ) -> None:
        """Load a local metric checkpoint and configure the inference device."""
        super().__init__()
        if model_name != "depth_anything_v2" or encoder not in ENCODER_CONFIGS:
            raise ValueError("choose Depth Anything V2 with a vits, vitb, or vitl metric encoder")
        if not (0 < min_depth < max_depth) or input_size < PATCH_SIZE:
            raise ValueError("invalid depth interval or input size")
        if model_path is None or not Path(model_path).is_file():
            raise FileNotFoundError(f"Depth Anything V2 metric checkpoint not found: {model_path}")
        try:
            from depth_anything_v2.dpt import DepthAnythingV2
        except ModuleNotFoundError as error:
            if error.name == "depth_anything_v2":
                raise ImportError(
                    "add the official Depth Anything V2 metric_depth directory to PYTHONPATH"
                ) from error
            raise ImportError(f"Depth Anything V2 dependency unavailable: {error.name}") from error

        features, out_channels = ENCODER_CONFIGS[encoder]
        self.model = DepthAnythingV2(
            encoder=encoder, features=features, out_channels=out_channels, max_depth=max_depth,
        )
        self.model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.input_size = input_size
        self.register_buffer("rgb_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("rgb_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.to(device)
        self.eval()

    @torch.inference_mode()
    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        """Return metric depth for inference."""
        return self.forward_with_grad(rgb)

    def forward_with_grad(self, rgb: torch.Tensor) -> torch.Tensor:
        """Return (batch, 1, height, width) metric depth with input gradients.

        Input is a floating point (batch, 3, height, width) tensor in [0, 1].
        The model applies the upstream RGB normalization and a patch-aligned
        resize before returning depth at the original resolution.
        """
        if rgb.ndim != 4 or rgb.shape[1] != 3 or min(rgb.shape) == 0 or not rgb.is_floating_point():
            raise ValueError("expected a nonempty floating point RGB tensor of shape (B, 3, H, W)")
        height, width = rgb.shape[-2:]
        scale = self.input_size / min(height, width)
        inference_shape = tuple(
            max(ceil(self.input_size / PATCH_SIZE), round(dimension * scale / PATCH_SIZE)) * PATCH_SIZE
            for dimension in (height, width)
        )
        image = rgb.to(self.rgb_mean)
        image = functional.interpolate(image, inference_shape, mode="bicubic", align_corners=False)
        prediction = self.model((image - self.rgb_mean) / self.rgb_std)
        depth = functional.interpolate(
            prediction[:, None], (height, width), mode="bilinear", align_corners=True,
        )
        return depth.clamp(self.min_depth, self.max_depth)

    def estimate(self, rgb_np: np.ndarray) -> np.ndarray:
        """Estimate an (H, W) metric depth map from uint8 or [0, 1] float RGB."""
        if rgb_np.ndim != 3 or rgb_np.shape[-1] != 3:
            raise ValueError("expected an RGB image of shape (H, W, 3)")
        if rgb_np.dtype != np.uint8 and not np.issubdtype(rgb_np.dtype, np.floating):
            raise ValueError("expected uint8 or floating point RGB values")
        rgb = torch.from_numpy(np.ascontiguousarray(rgb_np)).permute(2, 0, 1)[None].float()
        if rgb_np.dtype == np.uint8:
            rgb /= 255.0
        return self(rgb)[0, 0].cpu().numpy()
