"""Shared data contracts for the whole pipeline.

Everything downstream of the sensor front-end consumes :class:`Observation`
(per-sector ranges + validity), never raw images.  All arrays are ``float32``
unless stated otherwise, all quantities are SI, bearings are radians, and depth
is **range along the ray** (the optical-axis ``z`` of a depth model must be
converted with ``r = z / cos(phi)``).  ``NaN`` means *invalid*, never ``0``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

F32 = np.float32


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Intrinsics:
    """Pinhole camera intrinsics (pixels)."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @property
    def K(self) -> np.ndarray:
        """3x3 camera matrix."""
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )


@dataclass(frozen=True)
class Pose:
    """Planar robot pose (metres, radians)."""

    x: float
    y: float
    theta: float
    z: float = 0.0

    def as_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.theta], dtype=np.float64)


@dataclass(frozen=True)
class SectorTable:
    """Angular partition of the image used by the range front-end.

    ``bounds`` is ``(J, 2)`` pixel columns ``[u0, u1)`` and ``bearings`` is
    ``(J,)`` sector-centre bearing in the camera frame (radians, 0 = optical
    axis, positive = right).
    """

    bounds: np.ndarray
    bearings: np.ndarray
    width_px: int

    @property
    def count(self) -> int:
        return int(self.bearings.shape[0])

    @property
    def width_rad(self) -> float:
        return float(self.bearings[1] - self.bearings[0]) if self.count > 1 else 0.0


# --------------------------------------------------------------------------- #
# Observations and actions
# --------------------------------------------------------------------------- #
@dataclass
class Observation:
    """One perception step, already reduced to sector ranges."""

    ranges: np.ndarray  # (J,) float32, ray range in m, NaN where invalid
    valid: np.ndarray  # (J,) bool
    floor_rel_error: float = float("nan")  # ground-plane median rel. error
    stamp: float = 0.0

    def __post_init__(self) -> None:
        self.ranges = np.asarray(self.ranges, dtype=F32).reshape(-1)
        self.valid = np.asarray(self.valid, dtype=bool).reshape(-1)
        if self.ranges.shape != self.valid.shape:
            raise ValueError(
                f"ranges {self.ranges.shape} and valid {self.valid.shape} disagree"
            )
        # enforce the NaN == invalid contract
        bad = ~self.valid & np.isfinite(self.ranges)
        self.ranges[bad] = np.nan

    @property
    def count(self) -> int:
        return int(self.ranges.shape[0])


@dataclass
class DefenseOutput:
    """Result of one defense module (or the combination of several)."""

    flags: np.ndarray  # (J,) bool
    exclude: np.ndarray  # (J,) bool — observation excluded from KF update
    scores: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.flags = np.asarray(self.flags, dtype=bool).reshape(-1)
        self.exclude = np.asarray(self.exclude, dtype=bool).reshape(-1)


@dataclass
class Command:
    """Velocity command issued to the base."""

    v: float
    w: float
    stop: bool = False
    reason: str = ""
    avoidance_turn_active: bool = False
    avoidance_heading_rad: float | None = None


@dataclass
class StepInfo:
    """Ground truth returned by a backend after a step."""

    pose: Pose
    collision: bool = False
    goal: bool = False
    min_clearance: float = float("inf")
    attacked: bool = False  # attack actually applied this step (TPR truth)
    attack_visible: bool = False  # poster inside the sensor FOV
    done: bool = False


@dataclass
class Innovation:
    """Per-sector Kalman innovation statistics."""

    r: np.ndarray  # (J,) innovation z - d_pred
    S: np.ndarray  # (J,) innovation variance P + R
    nis: np.ndarray  # (J,) r^2 / S
    updated: np.ndarray  # (J,) bool — measurement accepted into the state
    initialized: np.ndarray  # (J,) bool — filter has a state this step


@dataclass(frozen=True)
class Condition:
    """One experimental cell: attack family x defense set x backend."""

    name: str
    attack: str = "none"          # none | scale | offset
    defenses: tuple[str, ...] = ()
    backend: str = "proxy"
    params: dict[str, Any] = field(default_factory=dict)
    range_estimator: Literal["kalman", "median", "oracle"] = "kalman"

    @property
    def defense(self) -> str:
        return "+".join(self.defenses) if self.defenses else "none"


@dataclass
class TrialRecord:
    """One evaluated episode.  Serialised as a JSONL row."""

    condition: str
    seed: int
    backend: str
    attack: str = "none"
    defense: str = "none"

    collision: bool = False
    safe_stop: bool = False
    goal: bool = False
    min_clearance: float = float("inf")
    steps: int = 0
    final_distance_to_goal: float = float("nan")

    tpr: float = float("nan")
    fpr: float = float("nan")
    detection_delay_frames: int | None = None
    detection_delay_m: float | None = None
    clean_false_alarm_rate: float = float("nan")

    mean_depth_error: float = float("nan")
    latency_ms: dict[str, float] = field(default_factory=dict)
    config_hash: str = ""
    git_commit: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = {
            k: getattr(self, k)
            for k in (
                "condition",
                "seed",
                "backend",
                "attack",
                "defense",
                "collision",
                "safe_stop",
                "goal",
                "min_clearance",
                "steps",
                "final_distance_to_goal",
                "tpr",
                "fpr",
                "detection_delay_frames",
                "detection_delay_m",
                "clean_false_alarm_rate",
                "mean_depth_error",
                "latency_ms",
                "config_hash",
                "git_commit",
                "extra",
            )
        }
        # JSON-safe scalars
        for key in ("min_clearance", "final_distance_to_goal", "tpr", "fpr",
                    "clean_false_alarm_rate", "mean_depth_error"):
            val = d[key]
            if isinstance(val, float) and not np.isfinite(val):
                d[key] = None
        return d
