"""YAML -> validated dataclasses, overrides, and provenance hashing.

The config is the only place numbers live; modules receive explicit objects.
Paths are resolved relative to the project root (the directory holding
``config/``).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, get_args, get_origin, get_type_hints

import numpy as np
import yaml

from .shared_data_contracts import Intrinsics, SectorTable

CALIBRATION_HINT = (
    "calibration.yaml is missing or incomplete. Run "
    "`python scripts/03_calibrate_depth.py` (or `04_calibrate_defenses.py`) "
    "to generate it."
)


class ConfigError(RuntimeError):
    """Raised for invalid or missing configuration."""


# --------------------------------------------------------------------------- #
# Nested config dataclasses
# --------------------------------------------------------------------------- #
GAZEBO_CAMERA_SIZE_PX = 518
GAZEBO_CAMERA_HFOV_DEG = 60.0
GAZEBO_CAMERA_OVERRIDES = {
    "robot.hfov_deg": GAZEBO_CAMERA_HFOV_DEG,
    "robot.camera.hfov_deg": GAZEBO_CAMERA_HFOV_DEG,
    "robot.camera.width": GAZEBO_CAMERA_SIZE_PX,
    "robot.camera.height": GAZEBO_CAMERA_SIZE_PX,
}


@dataclass(frozen=True)
class CameraConfig:
    width: int = 640
    height: int = 480
    hfov_deg: float = 70.0
    fx: float | None = None
    fy: float | None = None
    cx: float | None = None
    cy: float | None = None

    def intrinsics(self) -> Intrinsics:
        fx = self.fx or (self.width / 2.0) / np.tan(np.deg2rad(self.hfov_deg) / 2.0)
        fy = self.fy or fx
        cx = self.cx if self.cx is not None else (self.width - 1) / 2.0
        cy = self.cy if self.cy is not None else (self.height - 1) / 2.0
        return Intrinsics(
            fx=float(fx), fy=float(fy), cx=float(cx), cy=float(cy),
            width=int(self.width), height=int(self.height),
        )


@dataclass(frozen=True)
class PlannerConfig:
    k_w: float = 1.5
    w_max: float = 1.0
    k_v: float = 1.0
    v_max: float = 0.5
    d_hard_stop: float = 0.45
    goal_radius: float = 0.3
    # reactive committed gap steering from (filtered) sector ranges
    d_avoid: float = 2.0
    avoid_angle_deg: float = 30.0
    avoid_commit_m: float = 2.0
    k_obs: float = 1.0
    side_bias: float = 0.05
    avoid_turn_v_max: float | None = None
    avoid_exit_on_clear_goal: bool = False
    avoid_goal_exit_clearance_m: float | None = None
    avoid_scan_for_goal: bool = False


@dataclass(frozen=True)
class PolicyConfig:
    n_stop: int = 5
    m_clear: int = 5
    v_max: float = 0.5
    decel: float = 0.8
    d_safe: float = 0.5
    sigma_k: float = 3.0


@dataclass(frozen=True)
class RobotConfig:
    sector_count: int = 8
    hfov_deg: float = 90.0
    sector_overlap: float = 0.0
    camera: CameraConfig = field(default_factory=CameraConfig)
    camera_height_m: float = 0.7
    robot_radius: float = 0.2
    max_range: float = 8.0
    odom_noise_kx: float = 0.05
    odom_noise_ky: float = 0.1
    wheel_drift_rate_cm_per_s: float = 0.02
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)

    def intrinsics(self) -> Intrinsics:
        return self.camera.intrinsics()

    def sector_table(self) -> SectorTable:
        from .sector_geometry_helpers import make_sector_table

        return make_sector_table(
            self.sector_count, np.deg2rad(self.hfov_deg),
            self.camera.width, self.sector_overlap,
        )


@dataclass(frozen=True)
class DepthConfig:
    model_name: str = "depth_anything_v2"
    encoder: str = "vits"
    checkpoint: str = "pretrained/Depth_Anything_V2_Metric_Indoor_Small.pth"
    hub_repo: str = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small"
    input_size: int = 518
    min_depth: float = 0.1
    max_depth: float = 20.0
    precision: str = "fp32"
    use_depth_calibration: bool = True
    device: str = "auto"          # auto -> cuda if available, else cpu
    num_threads: int = 4          # CPU-only; ignored on GPU
    batch_size: int = 1


@dataclass(frozen=True)
class AttackFamily:
    name: str
    alpha: float = 1.5
    delta_m: float = 1.0


@dataclass(frozen=True)
class EOTConfig:
    distance_range_m: tuple[float, float] = (0.5, 5.0)
    lateral_offset_range_m: tuple[float, float] = (-1.0, 1.0)
    yaw_range_deg: tuple[float, float] = (-30.0, 30.0)
    min_area_px: float = 1500.0
    brightness: float = 0.2
    contrast: float = 0.2
    gamma: tuple[float, float] = (0.8, 1.25)
    blur_prob: float = 0.3
    noise_std: float = 0.01


@dataclass(frozen=True)
class Stage1Config:
    steps: int = 300
    learning_rate: float = 0.05
    tv_weight: float = 1e-4
    batch_views: int = 2
    val_interval: int = 25
    early_stop_patience: int = 4
    init: str = "noise"
    mask_dilate: float = 0.15
    wall_tol_m: float = 0.3
    checkpoint_interval: int = 50     # save last/best + log every N steps
    eot: EOTConfig = field(default_factory=EOTConfig)


@dataclass(frozen=True)
class Stage2Config:
    enabled: bool = True
    steps: int = 500
    learning_rate: float = 0.01
    render_resolution: tuple[int, int] = (640, 480)


@dataclass(frozen=True)
class AttackConfig:
    poster_width_m: float = 0.8
    poster_height_m: float = 0.6
    poster_texture_size: tuple[int, int] = (512, 384)  # W, H
    families: tuple[AttackFamily, ...] = (
        AttackFamily("scale", alpha=1.5),
        AttackFamily("offset", delta_m=1.0),
    )
    stage1: Stage1Config = field(default_factory=Stage1Config)
    stage2: Stage2Config = field(default_factory=Stage2Config)

    def family(self, name: str) -> AttackFamily:
        for f in self.families:
            if f.name == name:
                return f
        raise ConfigError(f"unknown attack family {name!r}; have {[f.name for f in self.families]}")


@dataclass(frozen=True)
class EvalConfig:
    n_trials: int = 100
    seed: int = 42
    wilson_ci_level: float = 0.95
    bootstrap_ci_bootstraps: int = 1000
    mcnemar_alternative: str = "exact"
    output_dir: str = "data/results"
    max_steps: int = 400
    dt: float = 0.1
    flush_every: int = 1              # append+flush after each trial
    checkpoint_every: int = 25        # write aggregate snapshot every N trials
    conditions: tuple[str, ...] = ()
    primary_metrics: tuple[str, ...] = (
        "collision_rate", "safe_stop_rate", "goal_completion_rate",
        "min_clearance", "detection_tpr", "detection_fpr",
        "detection_delay_frames", "clean_scene_false_alarm_rate",
        "latency_total_ms",
    )


@dataclass(frozen=True)
class RangeNoiseModel:
    """``R(d) = (a + b * d) ** 2`` variance model for range noise."""

    a: float = 0.05
    b: float = 0.02

    def std(self, d: Any) -> Any:
        return self.a + self.b * np.asarray(d, dtype=np.float64)

    def var(self, d: Any) -> Any:
        s = self.std(d)
        return s * s


@dataclass(frozen=True)
class Calibration:
    range_noise: RangeNoiseModel = field(default_factory=RangeNoiseModel)
    q_per_step: float = 0.01
    init_n0: int = 3
    nis_alpha: float = 0.01
    nis_threshold: float = 6.63
    window_m: int = 5
    window_tau: float = 6.63
    ground_threshold: float = 0.2
    ground_z_far: float = 5.0
    disagreement_threshold: float = 0.3
    source: str = "prior"

    def R(self, d: Any) -> Any:
        return self.range_noise.var(d)


@dataclass(frozen=True)
class ProjectConfig:
    root: Path
    robot: RobotConfig
    depth: DepthConfig
    attack: AttackConfig
    eval: EvalConfig
    calibration: Calibration
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def sector_table(self) -> SectorTable:
        return self.robot.sector_table()

    def path(self, p: str | Path) -> Path:
        p = Path(p)
        return p if p.is_absolute() else self.root / p


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _coerce(value: Any, tp: Any) -> Any:
    origin = get_origin(tp)
    if origin is tuple and isinstance(value, list):
        return tuple(value)
    return value


def _build(cls: type, data: dict[str, Any] | None) -> Any:
    """Instantiate ``cls`` from a dict, recursing into nested dataclasses."""
    data = dict(data or {})
    hints = get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        tp = hints.get(f.name, Any)
        val = data[f.name]
        if is_dataclass(tp) and isinstance(val, dict):
            val = _build(tp, val)
        else:
            val = _coerce(val, tp)
        kwargs[f.name] = val
    try:
        return cls(**kwargs)
    except TypeError as exc:  # unknown YAML keys should be loud
        raise ConfigError(f"bad config for {cls.__name__}: {exc}") from exc


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"missing config file: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a mapping")
    return data


CONFIG_SECTIONS = {"robot", "depth", "depth_model", "attack", "eval", "calibration"}


def _apply_overrides(
    data: dict[str, Any], overrides: dict[str, Any] | None, section: str,
) -> None:
    """Apply overrides for one config file, preserving unqualified paths."""
    for dotted, value in (overrides or {}).items():
        keys = dotted.split(".")
        if len(keys) > 1 and keys[0] in CONFIG_SECTIONS:
            target_section = "depth" if keys[0] == "depth_model" else keys[0]
            if target_section != section:
                continue
            keys = keys[1:]
        node = data
        for key in keys[:-1]:
            node = node.setdefault(key, {})
            if not isinstance(node, dict):
                raise ConfigError(f"override {dotted!r} walks through a scalar")
        node[keys[-1]] = value


def _parse_cli_override(text: str) -> tuple[str, Any]:
    if "=" not in text:
        raise ConfigError(f"override must be key=value, got {text!r}")
    key, raw = text.split("=", 1)
    return key.strip(), yaml.safe_load(raw)


def parse_set_args(items: list[str] | None) -> dict[str, Any]:
    """Turn ``--set a.b=1`` strings into an override dict."""
    out: dict[str, Any] = {}
    for item in items or []:
        key, value = _parse_cli_override(item)
        out[key] = value
    return out


def load_config(
    root: str | Path,
    overrides: dict[str, Any] | None = None,
    require_calibration: bool = True,
) -> ProjectConfig:
    """Load all YAMLs under ``root/config`` and validate them."""
    root = Path(root).resolve()
    cfg_dir = root / "config"
    robot_d = _read_yaml(cfg_dir / "robot.yaml")
    depth_d = _read_yaml(cfg_dir / "depth_model.yaml")
    attack_d = _read_yaml(cfg_dir / "attack.yaml")
    eval_d = _read_yaml(cfg_dir / "eval.yaml")

    for section, data in (
        ("robot", robot_d), ("depth", depth_d), ("attack", attack_d), ("eval", eval_d),
    ):
        _apply_overrides(data, overrides, section)

    robot = _build(RobotConfig, robot_d)
    depth = _build(DepthConfig, depth_d)
    eval_cfg = _build(EvalConfig, eval_d)

    # attack needs the special ``families`` list-of-dataclasses handling
    attack_data = dict(attack_d)
    fam_raw = attack_data.pop("families", None)
    attack = _build(AttackConfig, attack_data)
    if fam_raw is not None:
        try:
            families = tuple(
                f if isinstance(f, AttackFamily) else AttackFamily(**f) for f in fam_raw
            )
        except TypeError as exc:
            raise ConfigError(f"bad attack family entry: {exc}") from exc
        attack = dataclasses.replace(attack, families=families)

    cal_path = cfg_dir / "calibration.yaml"
    if cal_path.exists():
        cal_d = _read_yaml(cal_path)
        _apply_overrides(cal_d, overrides, "calibration")
        calibration = _build(Calibration, cal_d)
    elif require_calibration:
        raise ConfigError(CALIBRATION_HINT)
    else:
        calibration = Calibration(source="default-prior")

    _validate(robot, depth, eval_cfg, calibration)

    raw = {
        "robot": robot_d, "depth_model": depth_d,
        "attack": attack_d, "eval": eval_d,
    }
    return ProjectConfig(
        root=root, robot=robot, depth=depth, attack=attack,
        eval=eval_cfg, calibration=calibration, raw=raw,
    )


def _validate(robot: RobotConfig, depth: DepthConfig, ev: EvalConfig,
              cal: Calibration) -> None:
    if robot.sector_count < 1:
        raise ConfigError("robot.sector_count must be >= 1")
    if not (0 < robot.hfov_deg <= 180):
        raise ConfigError("robot.hfov_deg must be in (0, 180]")
    if robot.robot_radius <= 0:
        raise ConfigError("robot.robot_radius must be > 0")
    if depth.min_depth <= 0 or depth.max_depth <= depth.min_depth:
        raise ConfigError("depth bounds must satisfy 0 < min_depth < max_depth")
    if ev.n_trials < 1:
        raise ConfigError("eval.n_trials must be >= 1")
    if ev.dt <= 0:
        raise ConfigError("eval.dt must be > 0")
    if not (0 < cal.nis_alpha < 1):
        raise ConfigError("calibration.nis_alpha must be in (0, 1)")
    if cal.q_per_step <= 0:
        raise ConfigError("calibration.q_per_step must be > 0")
    if robot.policy.n_stop < 1 or robot.policy.m_clear < 1:
        raise ConfigError("policy n_stop/m_clear must be >= 1")
    turn_speed_cap = robot.planner.avoid_turn_v_max
    if turn_speed_cap is not None and (
        isinstance(turn_speed_cap, bool)
        or not isinstance(turn_speed_cap, (int, float))
        or not 0 <= turn_speed_cap < float("inf")
    ):
        raise ConfigError("planner.avoid_turn_v_max must be finite and nonnegative")
    if robot.planner.avoid_scan_for_goal and not robot.planner.avoid_exit_on_clear_goal:
        raise ConfigError("planner.avoid_scan_for_goal requires avoid_exit_on_clear_goal")
    goal_exit_clearance = robot.planner.avoid_goal_exit_clearance_m
    if goal_exit_clearance is not None and (
        isinstance(goal_exit_clearance, bool)
        or not isinstance(goal_exit_clearance, (int, float))
        or not 0 < goal_exit_clearance < float("inf")
    ):
        raise ConfigError("planner.avoid_goal_exit_clearance_m must be finite and positive")
    if robot.planner.d_hard_stop <= robot.robot_radius:
        raise ConfigError("planner.d_hard_stop must exceed robot_radius")


# --------------------------------------------------------------------------- #
# Provenance
# --------------------------------------------------------------------------- #
def _jsonable(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if is_dataclass(obj):
        return {k: _jsonable(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def config_hash(cfg: ProjectConfig) -> str:
    """Stable short hash of every numeric/structural setting (not the root)."""
    payload = {
        "robot": _jsonable(cfg.robot),
        "depth": _jsonable(cfg.depth),
        "attack": _jsonable(cfg.attack),
        "eval": _jsonable(cfg.eval),
        "calibration": _jsonable(cfg.calibration),
    }
    if cfg.robot.planner.avoid_turn_v_max is None:
        # Preserve provenance for runs made before this optional cap existed.
        payload["robot"]["planner"].pop("avoid_turn_v_max")
    if not cfg.robot.planner.avoid_exit_on_clear_goal:
        payload["robot"]["planner"].pop("avoid_exit_on_clear_goal")
    if cfg.robot.planner.avoid_goal_exit_clearance_m is None:
        payload["robot"]["planner"].pop("avoid_goal_exit_clearance_m")
    if not cfg.robot.planner.avoid_scan_for_goal:
        payload["robot"]["planner"].pop("avoid_scan_for_goal")
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def save_calibration(cal: Calibration, path: str | Path) -> Path:
    """Write a calibration dataclass to YAML (inverse of the loader)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = _jsonable(cal)
    with path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, sort_keys=False)
    return path
