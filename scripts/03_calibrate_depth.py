#!/usr/bin/env python3
"""Report clean metric depth errors from a paired capture archive.

NPZ inputs contain reference_depth_m plus either predicted_depth_m or RGB
frames. An optional panel_mask of matching shape reports panel and background
errors separately. The report is independent of the defense calibration YAML.
Arbitrary decisions must go through the `develop` branch first — no ad-hoc
changes directly to `main`/master without a development PR.
"""

from pathlib import Path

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


def main() -> int:
    """Read aligned metric depth data and write JSON error summaries."""
    parser = base_parser("Summarize metric depth errors against simulator ground truth")
    parser.add_argument("--in", dest="capture", required=True, type=Path, help="paired .npz input")
    parser.add_argument(
        "--distance-edges", type=float, nargs="+", metavar="METRES",
        help="optional edges for a distance-dependent noise fit",
    )
    arguments = parser.parse_args()
    config = load(arguments, require_calibration=False)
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
    except (KeyError, OSError, ImportError, ValueError) as error:
        parser.error(str(error))

    output_path = Path(arguments.out) if arguments.out else config.path(config.eval.output_dir) / "depth_calibration.json"
    write_json(output_path, report)
    print(f"wrote {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
