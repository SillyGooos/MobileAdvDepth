#!/usr/bin/env python3
"""Report clean metric depth errors from a paired capture archive.

NPZ inputs contain reference_depth_m plus either predicted_depth_m or RGB
frames. An optional panel_mask of matching shape reports panel and background
errors separately. The report is independent of the defense calibration YAML.
Arbitrary decisions must go through the `develop` branch first — no ad-hoc
changes directly to `main`/master without a development PR.
"""

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from shared_cli_helpers import base_parser, load

from common.configuration_loader import ProjectConfig
from common.execution_runtime_helpers import write_json
from depth.depth_model_calibrator import summarize_depth_by_distance, summarize_depth_errors


def predict_depth_frames(config: ProjectConfig, rgb_frames: np.ndarray) -> np.ndarray:
    """Predict metric depth for aligned (frames, height, width, 3) RGB images."""
    import torch

    from depth import DepthModel

    if rgb_frames.ndim != 4 or rgb_frames.shape[-1] != 3 or len(rgb_frames) == 0:
        raise ValueError("rgb must have a nonempty (frames, height, width, 3) shape")
    depth = config.depth
    device = depth.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(depth.num_threads)
    model = DepthModel(
        depth.model_name, config.path(depth.checkpoint), depth.min_depth, depth.max_depth,
        encoder=depth.encoder, input_size=depth.input_size, device=device,
    )
    return np.stack([model.estimate(frame) for frame in rgb_frames])


def save_prediction_archive(
    output: Path, capture: np.lib.npyio.NpzFile, predictions: np.ndarray,
) -> None:
    """Save depth predictions alongside the aligned capture arrays for replay."""
    output.parent.mkdir(parents=True, exist_ok=True)
    arrays = {name: capture[name] for name in capture.files if name != "predicted_depth_m"}
    with NamedTemporaryFile(dir=output.parent, suffix=".npz", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        np.savez_compressed(temporary_path, **arrays, predicted_depth_m=predictions)
        temporary_path.replace(output)
    finally:
        temporary_path.unlink(missing_ok=True)


def save_depth_previews(
    output: Path, reference: np.ndarray, predicted: np.ndarray,
    rgb: np.ndarray | None, max_depth_m: float,
) -> None:
    """Write up to three evenly spaced frame comparisons with a shared metre scale."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if rgb is not None and rgb.shape != (*reference.shape, 3):
        raise ValueError("rgb must align with reference_depth_m for previews")
    output.mkdir(parents=True, exist_ok=True)
    selected_frames = np.linspace(0, len(reference) - 1, min(3, len(reference)), dtype=int)
    for frame_index in selected_frames:
        figure, axes = plt.subplots(1, 3 if rgb is not None else 2, figsize=(10, 3.4), layout="constrained")
        try:
            if rgb is not None:
                axes[0].imshow(rgb[frame_index])
                axes[0].set_title("RGB")
            for axis, depth_frame, label in zip(
                axes[-2:], (reference[frame_index], predicted[frame_index]),
                ("Simulator reference", "Predicted depth"), strict=True,
            ):
                valid_depth = np.ma.masked_where(
                    ~np.isfinite(depth_frame) | (depth_frame <= 0), depth_frame,
                )
                image = axis.imshow(valid_depth, cmap="viridis", vmin=0, vmax=max_depth_m)
                axis.set_title(label)
            for axis in axes:
                axis.axis("off")
            figure.colorbar(image, ax=axes[-2:], label="Depth (m)")
            figure.suptitle(f"Capture frame {frame_index}")
            figure.savefig(output / f"frame_{frame_index:04d}.png", dpi=160)
        finally:
            plt.close(figure)


def main() -> int:
    """Read aligned metric depth data and write JSON error summaries."""
    parser = base_parser("Summarize metric depth errors against simulator ground truth")
    parser.add_argument("--in", dest="capture", required=True, type=Path, help="paired .npz input")
    parser.add_argument(
        "--distance-edges", type=float, nargs="+", metavar="METRES",
        help="optional edges for a distance-dependent noise fit",
    )
    parser.add_argument("--predictions-out", type=Path, help="write aligned NPZ with predicted depth")
    parser.add_argument("--preview-dir", type=Path, help="write frame comparisons as PNG images")
    arguments = parser.parse_args()
    config = load(arguments, require_calibration=False)
    output_path = (
        Path(arguments.out) if arguments.out
        else config.path(config.eval.output_dir) / "depth_calibration.json"
    )
    output_paths = [path.resolve() for path in (
        arguments.capture, arguments.predictions_out, output_path,
    ) if path is not None]
    if len(set(output_paths)) != len(output_paths):
        parser.error("input, predictions, and report paths must be different")
    try:
        with np.load(arguments.capture, allow_pickle=False) as capture:
            reference = capture["reference_depth_m"]
            if reference.ndim != 3 or not len(reference):
                raise ValueError("reference_depth_m must have shape (frames, height, width)")
            if "predicted_depth_m" in capture:
                predicted = capture["predicted_depth_m"]
            else:
                predicted = predict_depth_frames(config, capture["rgb"])
            report = {"frames": len(reference), "overall": summarize_depth_errors(predicted, reference)}
            if arguments.distance_edges is not None:
                report["by_distance"] = summarize_depth_by_distance(
                    predicted, reference, np.asarray(arguments.distance_edges),
                )
            if "panel_mask" in capture:
                panel_mask = capture["panel_mask"]
                if panel_mask.shape != reference.shape or panel_mask.dtype != np.bool_:
                    raise ValueError("panel_mask must be boolean and match reference_depth_m")
                for region_name, region in (("panel", panel_mask), ("background", ~panel_mask)):
                    valid = region & np.isfinite(predicted) & np.isfinite(reference)
                    valid &= (predicted > 0) & (reference > 0)
                    report[region_name] = (
                        summarize_depth_errors(predicted[valid], reference[valid])
                        if np.any(valid) else {"valid_pixels": 0}
                    )
            if arguments.preview_dir is not None:
                rgb = capture["rgb"] if "rgb" in capture else None
                save_depth_previews(arguments.preview_dir, reference, predicted, rgb, config.depth.max_depth)
            if arguments.predictions_out is not None:
                save_prediction_archive(arguments.predictions_out, capture, predicted)
    except (KeyError, OSError, ImportError, ValueError) as error:
        parser.error(str(error))

    write_json(output_path, report)
    print(f"wrote {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
