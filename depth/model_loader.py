"""Depth model loader for metric monocular depth estimation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn


class DepthModel(nn.Module):
    """Thin wrapper around a metric depth model.

    Supported models: depth_anything_v2, zoe_depth, metric3d.
    Expects RGB input (H, W, 3) in [0, 1] and returns metric depth (H, W).
    """

    def __init__(self, model_name: str = "depth_anything_v2",
                 model_path: str | None = None,
                 min_depth: float = 0.1,
                 max_depth: float = 30.0) -> None:
        super().__init__()
        self.model_name = model_name
        self.model_path = Path(model_path) if model_path else None
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.model: nn.Module | None = None
        self._load_model()

    def _load_model(self) -> None:
        """Load model weights from disk or hub."""
        raise NotImplementedError(
            f"Backend {self.model_name} not wired up yet. "
            "Fill in loader for Depth Anything V2 / ZoeDepth here."
        )

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        """Run inference.

        Args:
            rgb: (B, 3, H, W) tensor in [0, 1].

        Returns:
            depth: (B, 1, H, W) metric depth in meters.
        """
        if self.model is None:
            raise RuntimeError("Depth model not loaded.")
        with torch.no_grad():
            depth = self.model(rgb)
        depth = torch.clamp(depth, self.min_depth, self.max_depth)
        return depth

    def estimate(self, rgb_np: np.ndarray) -> np.ndarray:
        """Estimate depth from a NumPy RGB image.

        Args:
            rgb_np: (H, W, 3) uint8 or float [0, 1].

        Returns:
            depth_np: (H, W) float32 depth in meters.
        """
        img = rgb_np
        if img.dtype == np.uint8:
            img = img.astype(np.float32) / 255.0
        tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
        depth = self.forward(tensor)
        return depth.squeeze().cpu().numpy().astype(np.float32)
