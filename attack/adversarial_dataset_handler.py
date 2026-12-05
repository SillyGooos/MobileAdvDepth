"""Utility functions for generating and loading adversarial attack datasets.

Handles:
- Load clean recordings (camera frames + odom).
- Load Stage 1 or Stage 2 posters.
- Render attacked frames for replay evaluation.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import torch
from PIL import Image


class AttackDataset:
    """Simple dataset for loading attack frames."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.frames: List[Path] = list(self.root.rglob("*.png")) + list(self.root.rglob("*.jpg"))

    def load_frame(self, frame_path: Path) -> torch.Tensor:
        """Load a single RGB frame as a torch tensor (3, H, W)."""
        with Image.open(frame_path) as image:
            img = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        return torch.from_numpy(img).permute(2, 0, 1)

    def load_poster(self, poster_path: Path) -> torch.Tensor:
        """Load the optimized poster texture (3, H, W)."""
        # Assume tensor saved with torch.save
        return torch.load(poster_path, map_location="cpu")