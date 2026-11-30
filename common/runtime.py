"""Runtime helpers: device selection, seeding, atomic JSON, checkpoints.

These make every script safe to run on Kaggle (GPU or CPU), resumable, and
crash-tolerant: results are appended to JSONL and flushed, posters/optimizers
are checkpointed to ``.pt`` + ``.json`` at a fixed interval.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np


# --------------------------------------------------------------------------- #
# Device / determinism
# --------------------------------------------------------------------------- #
def resolve_device(spec: str = "auto") -> str:
    """Return a torch device string.  Falls back to CPU without torch."""
    spec = (spec or "auto").lower()
    if spec == "auto":
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:  # pragma: no cover - torch optional
            return "cpu"
    return spec


def device_summary() -> dict[str, Any]:
    """Human-readable device/driver information for logs."""
    info: dict[str, Any] = {"device": resolve_device("auto")}
    try:
        import torch

        info.update(
            {
                "torch": torch.__version__,
                "cuda_available": bool(torch.cuda.is_available()),
                "cuda_version": torch.version.cuda,
            }
        )
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_memory_gb"] = round(
                torch.cuda.get_device_properties(0).total_memory / 1e9, 1
            )
    except Exception:
        info["torch"] = None
    return info


def seed_everything(seed: int, *, deterministic: bool = False) -> np.random.Generator:
    """Seed Python/NumPy/Torch and return a dedicated NumPy generator.

    The returned generator is the *only* RNG a trial should use; global RNGs
    are seeded for third-party libraries only.
    """
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.use_deterministic_algorithms(True, warn_only=True)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except Exception:
        pass
    return np.random.default_rng(seed)


def trial_rng(seed: int, condition_id: int) -> np.random.Generator:
    """Deterministic per-trial generator derived from (seed, condition)."""
    ss = np.random.SeedSequence([int(seed), int(condition_id)])
    return np.random.default_rng(ss)


# --------------------------------------------------------------------------- #
# Durable JSON I/O
# --------------------------------------------------------------------------- #
def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: str | Path, obj: Any, *, indent: int = 2) -> Path:
    """Atomically write JSON (survives interrupted runs)."""
    path = Path(path)
    ensure_dir(path.parent)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, indent=indent, default=_default)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return path


def append_jsonl(path: str | Path, obj: Any, *, flush: bool = True) -> Path:
    """Append one JSON object to a JSONL file, flushing/fsyncing by default."""
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, default=_default) + "\n")
        if flush:
            fh.flush()
            os.fsync(fh.fileno())
    return path


def write_jsonl(path: str | Path, rows: list[Any]) -> Path:
    """Atomically overwrite a JSONL file with ``rows``."""
    path = Path(path)
    ensure_dir(path.parent)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, default=_default) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return path


def read_jsonl(path: str | Path) -> Iterator[dict]:
    path = Path(path)
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                # tolerate a truncated final line after a crash
                continue


def read_json(path: str | Path, default: Any = None) -> Any:
    path = Path(path)
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"object of type {type(obj).__name__} is not JSON serialisable")


# --------------------------------------------------------------------------- #
# Git provenance
# --------------------------------------------------------------------------- #
def git_commit(root: str | Path) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        return out.stdout.strip() if out.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


# --------------------------------------------------------------------------- #
# Run context
# --------------------------------------------------------------------------- #
@dataclass
class RunContext:
    """Everything a script needs to locate and tag its outputs."""

    root: Path
    out_dir: Path
    config_hash: str
    git_commit: str
    seed: int
    device: str

    @classmethod
    def create(cls, root: str | Path, out_dir: str | Path, *,
               config_hash: str = "", seed: int = 0,
               device: str = "auto") -> "RunContext":
        root = Path(root).resolve()
        out_dir = Path(out_dir)
        if not out_dir.is_absolute():
            out_dir = root / out_dir
        ensure_dir(out_dir)
        return cls(
            root=root,
            out_dir=out_dir,
            config_hash=config_hash,
            git_commit=git_commit(root),
            seed=int(seed),
            device=resolve_device(device),
        )

    def provenance(self) -> dict[str, Any]:
        return {
            "config_hash": self.config_hash,
            "git_commit": self.git_commit,
            "seed": self.seed,
            "device": self.device,
            "root": str(self.root),
            "out_dir": str(self.out_dir),
        }

    def path(self, *parts: str) -> Path:
        p = self.out_dir.joinpath(*parts)
        ensure_dir(p.parent)
        return p
