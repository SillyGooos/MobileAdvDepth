#!/usr/bin/env python3
"""Write UniDepth V2 predictions for aligned Gazebo captures in metres."""

from pathlib import Path
from time import perf_counter

import numpy as np

from shared_cli_helpers import base_parser, load
from common.execution_runtime_helpers import resolve_device, write_json


def main() -> int:
    """Run RGB-only inference with simulator camera intrinsics and log timing."""
    parser = base_parser(__doc__)
    parser.add_argument("--in", dest="capture", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True,
                        help="local UniDepth checkpoint directory with config and safetensors")
    parser.add_argument("--timing-out", type=Path, required=True)
    args = parser.parse_args()
    if not args.out:
        parser.error("--out is required")
    output = Path(args.out)
    if len({path.resolve() for path in (output, args.capture, args.timing_out)}) != 3:
        parser.error("capture, predictions, and timing paths must be distinct")

    import torch
    from unidepth.models import UniDepthV2

    config = load(args, require_calibration=False)
    device = resolve_device(config.depth.device)
    if device == "cpu":
        torch.set_num_threads(config.depth.num_threads)
    camera = config.robot.intrinsics()
    intrinsics = torch.tensor([
        [camera.fx, 0.0, camera.cx],
        [0.0, camera.fy, camera.cy],
        [0.0, 0.0, 1.0],
    ], device=device, dtype=torch.float32)
    model = UniDepthV2.from_pretrained(str(args.weights.resolve()), local_files_only=True)
    model = model.to(device).eval()

    with np.load(args.capture, allow_pickle=False) as archive:
        frames = archive["rgb"]
        reference = archive["reference_depth_m"]
        timestamps = archive["timestamp_s"]
        if (frames.ndim != 4 or frames.shape[1:] != (camera.height, camera.width, 3)
                or not len(frames) or frames.dtype != np.uint8
                or reference.shape != frames.shape[:3] or timestamps.shape != (len(frames),)):
            parser.error("capture must contain nonempty, aligned uint8 RGB and reference depth")
        predictions = np.empty(reference.shape, dtype=np.float32)
        timing_ms = []
        with torch.inference_mode():
            for index, frame in enumerate(frames):
                image = torch.from_numpy(frame).permute(2, 0, 1).to(device)
                started = perf_counter()
                depth = model.infer(image, camera=intrinsics)["depth"]
                prediction = depth[0, 0].float().cpu().numpy()
                elapsed_ms = (perf_counter() - started) * 1000
                if prediction.shape != reference.shape[1:]:
                    raise ValueError(f"unexpected depth shape {prediction.shape}")
                predictions[index] = prediction
                timing_ms.append(elapsed_ms)
                if (index + 1) % 20 == 0 or index + 1 == len(frames):
                    print(f"predicted {index + 1}/{len(frames)} frames", flush=True)
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output, rgb=frames, timestamp_s=timestamps, reference_depth_m=reference,
            predicted_depth_m=predictions,
        )
    steady_times = timing_ms[1:] or timing_ms
    write_json(args.timing_out, {
        "model": args.weights.name, "device": device, "frames": len(frames),
        "first_frame_ms": timing_ms[0], "median_ms": float(np.median(steady_times)),
        "p95_ms": float(np.percentile(steady_times, 95)),
        "camera_intrinsics": intrinsics.cpu().tolist(),
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
