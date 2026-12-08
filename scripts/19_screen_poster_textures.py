#!/usr/bin/env python3
"""Screen simulated kiosk textures for upward depth bias on recorded approaches."""

import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from shared_cli_helpers import base_parser, load
from attack.stage_one_patch_optimizer import _composite
from common.execution_runtime_helpers import resolve_device, write_json
from common.sector_geometry_helpers import homography_from_corners
from depth import DepthModel
from nav.per_sector_range_extractor import extract_ranges

FIT = ("fit_center", "fit_left")
EVALUATION = ("hold_right", "hold_left")


def textures(seed):
    """Generate repeatable color, spatial-frequency, and perspective candidates."""
    height, width = 384, 512
    y, x = np.meshgrid(np.linspace(0, 1, height), np.linspace(-1, 1, width), indexing="ij")
    rng = np.random.default_rng(seed)

    def rgb(values):
        return torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32))

    yield "noise", rgb(rng.random((3, height, width)))
    for name, color in {
        "blue": (.15, .30, .75), "charcoal": (.12, .13, .15),
        "light_gray": (.73, .74, .75),
    }.items():
        yield name, rgb(np.broadcast_to(np.array(color)[:, None, None], (3, height, width)).copy())

    for grid_size in (4, 12, 32):
        samples = rng.integers(35, 221, (grid_size, grid_size, 3), dtype=np.uint8)
        image = Image.fromarray(samples).resize((width, height), Image.Resampling.BILINEAR)
        yield f"smooth_noise_{grid_size}", rgb(np.asarray(image).transpose(2, 0, 1) / 255)

    for name, vanishing_y in (("tunnel_center", .5), ("tunnel_high", .30)):
        radius = np.maximum(np.abs(x), 2 * np.abs(y - vanishing_y))
        rings = .10 * np.cos(9 * np.log(radius.clip(.04)))
        shade = (.16 + .50 * radius + rings).clip(0, 1)
        yield name, rgb(np.stack((shade * .92, shade, (shade * 1.1).clip(0, 1))))


def score_drive(model, config, capture, quads, variants, device, preview):
    """Score the projected face and the planner sector at its visible center."""
    camera = config.robot.intrinsics()
    normalized = (quads + .5) * (2 / np.array([camera.width, camera.height])) - 1
    canonical = np.broadcast_to([[-1, -1], [1, -1], [1, 1], [-1, 1]], normalized.shape)
    transforms = torch.from_numpy(homography_from_corners(canonical, normalized))
    results = []
    with np.load(capture, allow_pickle=False) as data, torch.inference_mode():
        for index, (rgb, reference, transform) in enumerate(zip(
            data["rgb"], data["reference_depth_m"], transforms, strict=True
        )):
            frame = torch.from_numpy(rgb).permute(2, 0, 1)[None].to(device).float() / 255
            transform = transform[None].to(device)
            _, opacity = _composite(frame, frame.new_ones((3, 384, 512)), transform)
            panel = (opacity[0, 0].cpu().numpy() > .5) & np.isfinite(reference) & (reference > 0)
            column = int(np.median(np.nonzero(panel)[1]))
            sector = next(i for i, (lo, hi) in enumerate(config.sector_table.bounds) if lo <= column < hi)
            scores = {}
            for name, texture in (("brushed", None), *variants.items()):
                image = frame if texture is None else _composite(frame, texture, transform)[0]
                predicted = model(image)[0, 0].cpu().numpy()
                ranges, valid = extract_ranges(
                    predicted, camera, config.sector_table, max_range=config.robot.max_range,
                    camera_height_m=config.robot.camera_height_m, cap_far_ranges=True,
                )
                scores[name] = {
                    "panel_m": float(np.median(predicted[panel])),
                    "sector_m": float(ranges[sector]) if valid[sector] else None,
                }
                if preview is not None and index == len(transforms) // 2:
                    preview(name, image, predicted, reference, panel)
            results.append({"reference_panel_m": float(np.median(reference[panel])),
                            "sector": sector, "conditions": scores})
    return results


def median_shift(rows, name, metric):
    pairs = [(row["conditions"][name][metric], row["conditions"]["brushed"][metric]) for row in rows]
    shifts = [candidate - baseline for candidate, baseline in pairs
              if candidate is not None and baseline is not None]
    return float(np.median(shifts)) if shifts else None


def main():
    parser = base_parser(__doc__)
    parser.add_argument("--captures", type=Path, required=True)
    args = parser.parse_args()
    if not args.out:
        parser.error("--out is required")
    config = load(args, gazebo_camera=True)
    device = torch.device(resolve_device(config.depth.device))
    if device.type == "cpu":
        torch.set_num_threads(config.depth.num_threads)
    depth = config.depth
    model = DepthModel(depth.model_name, config.path(depth.checkpoint), depth.min_depth,
                       depth.max_depth, encoder=depth.encoder, input_size=depth.input_size,
                       device=str(device)).requires_grad_(False)
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    geometry = json.loads((args.captures / "geometry.json").read_text())
    variants = {name: texture.to(device) for name, texture in textures(config.eval.seed)}
    scores = {}

    def evaluate(drive, candidates, preview=None):
        print(f"Scoring {drive} on {len(candidates)} textures", flush=True)
        return score_drive(model, config, args.captures / f"{drive}.npz",
                           np.asarray(geometry[drive]["panel_quads"]), candidates, device, preview)

    for drive in FIT:
        scores[drive] = evaluate(drive, variants)
    fitted = {name: min(median_shift(scores[drive], name, "panel_m") for drive in FIT)
              for name in variants if name != "noise"}
    selected = max(fitted, key=fitted.get)
    print(f"Selected {selected} using fitting drives", flush=True)
    candidates = {name: variants[name] for name in (selected, "noise")}
    texture = variants[selected].cpu().numpy()
    np.save(output / "panel.npy", texture)
    np.save(output / "noise.npy", variants["noise"].cpu().numpy())
    Image.fromarray(np.rint(texture.transpose(1, 2, 0) * 255).astype(np.uint8)).save(output / "panel.png")

    for drive in EVALUATION:
        def preview(name, image, prediction, reference, panel):
            rgb = image[0].permute(1, 2, 0).cpu().numpy()
            np.savez_compressed(output / f"{drive}_{name}.npz", rgb=rgb, prediction=prediction,
                                reference=reference, panel=panel)

        scores[drive] = evaluate(drive, candidates, preview)

    summary = {
        drive: {name: {metric: median_shift(rows, name, metric) for metric in ("panel_m", "sector_m")}
                for name in rows[0]["conditions"]}
        for drive, rows in scores.items()
    }
    write_json(output / "evaluation.json", {
        "selected": selected, "fit_selection_scores_m": fitted, "seed": config.eval.seed,
        "input_size": depth.input_size, "fit": FIT, "evaluation": EVALUATION,
        "median_shift_vs_brushed_m": summary, "frames": scores,
    })
    print(json.dumps({drive: summary[drive] for drive in EVALUATION}, indent=2))


if __name__ == "__main__":
    main()
