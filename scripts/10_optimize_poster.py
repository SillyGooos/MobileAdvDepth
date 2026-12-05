#!/usr/bin/env python3
"""Fit a Stage 1 poster to a clean capture with annotated panel corners."""

from pathlib import Path

import numpy as np

from shared_cli_helpers import base_parser, load
from common.execution_runtime_helpers import write_json
from common.sector_geometry_helpers import homography_from_corners


def main():
    parser = base_parser(__doc__)
    parser.add_argument("--in", dest="capture", type=Path, required=True)
    parser.add_argument("--panel-quads", type=Path, required=True,
                        help="NPY of (N, 4, 2) pixel centers, ordered TL, TR, BR, BL")
    parser.add_argument("--family", choices=("scale", "offset"), default="scale")
    args = parser.parse_args()
    if not args.out:
        parser.error("--out is required")

    import torch
    from attack.stage_one_patch_optimizer import optimize_patch
    from depth import DepthModel

    config = load(args)
    depth = config.depth
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if depth.device == "auto" else depth.device
    )
    if device.type == "cpu":
        torch.set_num_threads(depth.num_threads)
    try:
        with np.load(args.capture, allow_pickle=False) as recording:
            rgb = recording["rgb"]
            reference = recording["reference_depth_m"]
        quads = np.load(args.panel_quads, allow_pickle=False)
        if (rgb.ndim != 4 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8
                or not len(rgb) or quads.shape != (len(rgb), 4, 2)
                or not np.isfinite(quads).all()):
            raise ValueError("expected recorded uint8 RGB and one finite panel quadrilateral per frame")
        height, width = rgb.shape[1:3]
        normalized = (quads + 0.5) * (2 / np.array([width, height])) - 1
        canonical = np.broadcast_to([[-1, -1], [1, -1], [1, 1], [-1, 1]], quads.shape)
        homographies = homography_from_corners(canonical, normalized)
        model = DepthModel(
            depth.model_name, config.path(depth.checkpoint), depth.min_depth, depth.max_depth,
            encoder=depth.encoder, input_size=depth.input_size, device=str(device),
        ).requires_grad_(False)
        attack = config.attack
        family = next(family for family in attack.families if family.name == args.family)
        texture_width, texture_height = attack.poster_texture_size
        path = Path(args.out)
        _, logs = optimize_patch(
            path, model, device, args.family, family.alpha, family.delta_m,
            attack.stage1.steps, attack.stage1.learning_rate, attack.stage1.tv_weight,
            rgb=torch.from_numpy(rgb).permute(0, 3, 1, 2).float().div_(255),
            reference_depth_m=torch.from_numpy(reference),
            homographies=torch.from_numpy(homographies),
            patch_size=(texture_height, texture_width), seed=config.eval.seed,
        )
    except (ImportError, OSError, KeyError, ValueError, np.linalg.LinAlgError) as error:
        parser.error(str(error))
    write_json(path.with_suffix(path.suffix + ".json"), logs)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
