"""Shared CLI helpers for every numbered script.

Usage pattern::

    python scripts/06_evaluate_proxy_backend.py --set eval.n_trials=10 --device cpu \
        --out data/results/smoke.jsonl --limit 5

All scripts accept ``--root``, repeated ``--set key=value``, ``--device``,
``--seed``, ``--out``, ``--limit`` and ``--no-resume``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.configuration_loader import GAZEBO_CAMERA_OVERRIDES, GAZEBO_CAMERA_SIZE_PX, load_config, parse_set_args  # noqa: E402


def base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--root", default=str(ROOT), help="project root (holds config/)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override any YAML value, e.g. --set eval.n_trials=10")
    p.add_argument("--device", default=None,
                   help="auto|cpu|cuda|cuda:0 (overrides depth.device)")
    p.add_argument("--seed", type=int, default=None, help="override eval.seed")
    p.add_argument("--out", default=None, help="output path (script-specific)")
    p.add_argument("--limit", type=int, default=None,
                   help="cap the number of seeds/trials for a quick run")
    p.add_argument("--no-resume", action="store_true",
                   help="ignore existing results instead of resuming")
    return p


def load(args, require_calibration: bool = True, *, gazebo_camera: bool = False):
    """Load the stored configuration and apply optional live Gazebo defaults."""
    overrides = dict(GAZEBO_CAMERA_OVERRIDES) if gazebo_camera else {}
    overrides.update(parse_set_args(args.set))
    if args.device:
        overrides["depth.device"] = args.device
    if args.seed is not None:
        overrides["eval.seed"] = args.seed
    return load_config(args.root, overrides, require_calibration=require_calibration)


def uses_square_gazebo_camera(depth_shape: tuple[int, ...]) -> bool:
    """Identify captures made with the native square Gazebo camera profile."""
    return depth_shape[-2:] == (GAZEBO_CAMERA_SIZE_PX, GAZEBO_CAMERA_SIZE_PX)
