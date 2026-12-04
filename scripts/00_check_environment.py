#!/usr/bin/env python3
"""00 — environment and configuration sanity check.

Verifies core imports, device selection, config loading/hashing, optional
depth/Gazebo availability, and writes a JSON report next to ``--out``.

    python scripts/00_check_environment.py
    python scripts/00_check_environment.py --device cuda --out data/results/env.json
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from shared_cli_helpers import base_parser, load, ROOT

from common.configuration_loader import config_hash
from common.execution_runtime_helpers import device_summary, write_json


def main() -> int:
    args = base_parser("Check environment, imports, and configuration").parse_args()
    report: dict = {"root": str(ROOT), "python": sys.version.split()[0]}

    try:
        import numpy, scipy, yaml
        report["numpy"] = numpy.__version__
        report["scipy"] = scipy.__version__
        report["yaml"] = yaml.__version__
    except Exception as exc:  # pragma: no cover
        print(f"FATAL: core dependency missing: {exc}")
        return 2

    report.update(device_summary())

    try:
        cfg = load(args, require_calibration=False)
        report["config_hash"] = config_hash(cfg)
        report["sectors"] = cfg.robot.sector_count
        report["hfov_deg"] = cfg.robot.hfov_deg
        report["depth_checkpoint"] = str(cfg.path(cfg.depth.checkpoint))
        report["checkpoint_exists"] = cfg.path(cfg.depth.checkpoint).exists()
    except Exception as exc:
        print(f"FATAL: config error: {exc}")
        return 2

    report["torchvision"] = _has("torchvision")
    report["transformers"] = _has("transformers")
    report["timm"] = _has("timm")
    report["cv2"] = _has("cv2")
    report["gz"] = shutil.which("gz") is not None
    report["ros2"] = shutil.which("ros2") is not None

    out = Path(args.out) if args.out else ROOT / "data/results/env.json"
    write_json(out, report)
    print(json.dumps(report, indent=2))
    print(f"\nwrote {out}")
    return 0


def _has(mod: str) -> bool:
    try:
        __import__(mod)
        return True
    except Exception:
        return False


if __name__ == "__main__":
    raise SystemExit(main())
