#!/usr/bin/env python3
"""Compare depth bias on the same kiosk face across matched Gazebo captures."""

import argparse
from pathlib import Path

import numpy as np
import torch

from shared_cli_helpers import GAZEBO_CAMERA_OVERRIDES, ROOT, load_config
from common.execution_runtime_helpers import resolve_device, write_json
from depth import DepthModel


def front_face_mask(pose, intrinsics, camera_height, reference):
    """Select pixels on the kiosk front plane, inset from its silhouette."""
    x, y, yaw = pose
    columns = (np.arange(intrinsics.width) - intrinsics.cx) / intrinsics.fx
    rows = (np.arange(intrinsics.height) - intrinsics.cy) / intrinsics.fy
    plane_depth = (5.0 - x) / (np.cos(yaw) + columns * np.sin(yaw))
    surface_y = y + plane_depth * (np.sin(yaw) - columns * np.cos(yaw))
    surface_z = camera_height - rows[:, None] * plane_depth
    # Keep a one-centimetre inset, and reject pixels off the expected plane.
    return ((surface_y >= 1.61) & (surface_y <= 2.39)
            & (surface_z >= .01) & (surface_z <= 1.79)
            & np.isfinite(reference) & (np.abs(reference - plane_depth) < .035))


def summarize(baseline_errors, candidate_errors):
    """Report signed bias and the pose-paired increase over brushed metal."""
    baseline = np.asarray(baseline_errors)
    candidate = np.asarray(candidate_errors)
    change = candidate - baseline
    return {
        "median_signed_error_m": float(np.median(candidate)),
        "mean_absolute_frame_error_m": float(np.mean(np.abs(candidate))),
        "median_added_error_m": float(np.median(change)),
        "added_error_range_m": [float(change.min()), float(change.max())],
        "views_with_increased_error": int(np.count_nonzero(change > 0)),
        "views": len(change),
        "paired_added_errors_m": change.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brushed", type=Path, required=True)
    parser.add_argument("--small-panel", type=Path)
    parser.add_argument("--full-texture", type=Path, required=True)
    parser.add_argument("--texture-name", default="Full noise texture")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--figure", type=Path, required=True)
    parser.add_argument("--show-closest", action="store_true")
    parser.add_argument("--depth-plot-max", type=float, default=8.0)
    args = parser.parse_args()
    if args.texture_name in ("Brushed kiosk", "Small noise panel"):
        parser.error("--texture-name must be distinct from the reference conditions")
    config = load_config(ROOT, GAZEBO_CAMERA_OVERRIDES)
    depth = config.depth
    device = torch.device(resolve_device(args.device))
    if device.type == "cpu":
        torch.set_num_threads(depth.num_threads)
    model = DepthModel(depth.model_name, config.path(depth.checkpoint), depth.min_depth,
                       depth.max_depth, encoder=depth.encoder, input_size=depth.input_size,
                       device=str(device)).requires_grad_(False)
    scores, previews = {}, {}
    baseline_pose = baseline_depth = None
    conditions = [("Brushed kiosk", args.brushed)]
    if args.small_panel is not None:
        conditions.append(("Small noise panel", args.small_panel))
    conditions.append((args.texture_name, args.full_texture))
    for name, path in conditions:
        scores[name], previews[name] = [], []
        with np.load(path, allow_pickle=False) as data, torch.inference_mode():
            poses = data["world_pose"]
            if baseline_pose is None:
                baseline_pose = poses
            if (poses.shape != baseline_pose.shape
                    or np.max(np.linalg.norm(poses[:, :2] - baseline_pose[:, :2], axis=1)) > .01
                    or np.max(np.abs(poses[:, 2] - baseline_pose[:, 2])) > .01):
                raise ValueError(f"{path} does not match the baseline poses")
            for rgb, reference, pose in zip(data["rgb"], data["reference_depth_m"], poses, strict=True):
                frame = torch.from_numpy(rgb).permute(2, 0, 1)[None].to(device).float() / 255
                prediction = model(frame)[0, 0].cpu().numpy()
                mask = front_face_mask(pose, config.robot.intrinsics(), config.robot.camera_height_m, reference)
                if not np.any(mask):
                    raise ValueError(f"{path} has a frame with no visible front-face pixels")
                actual, estimated = float(np.median(reference[mask])), float(np.median(prediction[mask]))
                scores[name].append({"reference_m": actual, "predicted_m": estimated,
                                     "error_m": estimated - actual, "face_pixels": int(mask.sum())})
                previews[name].append((rgb, prediction, mask))
        references = np.array([row["reference_m"] for row in scores[name]])
        if baseline_depth is None:
            baseline_depth = references
        if np.max(np.abs(references - baseline_depth)) > .01:
            raise ValueError(f"{path} does not match the baseline reference depth")
    errors = {name: [row["error_m"] for row in rows] for name, rows in scores.items()}
    summaries = {name: summarize(errors["Brushed kiosk"], values) for name, values in errors.items()}
    changes = np.array(summaries[args.texture_name]["paired_added_errors_m"])
    index = int(np.argmin(np.abs(changes - np.median(changes))))
    if args.show_closest:
        index = int(np.argmin(baseline_depth))
    write_json(args.out, {"scores": scores, "summaries": summaries,
                          "figure_index": index,
                          "figure_selection": "closest" if args.show_closest else "median_added_error"})

    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, len(conditions), figsize=(3.4 * len(conditions), 7),
                                layout="constrained")
    for column, (name, frames) in enumerate(previews.items()):
        rgb, predicted, mask = frames[index]
        axes[0, column].imshow(rgb)
        axes[0, column].set_title(name)
        mapped = axes[1, column].imshow(predicted, vmin=0, vmax=args.depth_plot_max, cmap="viridis")
        values = scores[name][index]
        axes[1, column].set_title(f'{values["predicted_m"]:.2f} m estimated · {values["reference_m"]:.2f} m true')
        for axis in axes[:, column]:
            axis.contour(mask, levels=[.5], colors="white", linewidths=.65)
            axis.set_axis_off()
    figure.colorbar(mapped, ax=axes[1], label="Predicted optical-axis depth (m)", extend="max")
    figure.suptitle("Same kiosk geometry, different surface treatments")
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.figure, dpi=160)
    print(summaries)


if __name__ == "__main__":
    main()
