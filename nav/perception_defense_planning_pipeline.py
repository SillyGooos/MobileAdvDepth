"""Per-step orchestration: perceive -> defend -> estimate -> act.

The pipeline consumes an :class:`Observation` (sector ranges), never images.
All defense modules see the same innovation statistics and the same response
policy, which is what makes their comparison fair.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from common.configuration_loader import ProjectConfig
from common.project_logger import get_logger
from common.shared_data_contracts import (Command, DefenseOutput, Innovation, Observation, Pose)
from defense.per_sector_kalman_filter import SectorKalmanFilter
from defense.nis_anomaly_gate import NISGate
from defense.student_t_robust_filter import StudentTDefense
from defense.temporal_geometric_consistency_checker import GroundPlaneCheck, WindowedClosingTest
from nav.reactive_planner import ReactivePlanner
from response.distance_aware_response_policy import ResponsePolicy

LOG = get_logger(__name__)

MEDIAN_WINDOW_FRAMES = 3

KNOWN_DEFENSES = ("nis", "temporal", "ground", "student_t")


@dataclass
class PipelineOutput:
    command: Command
    defense: DefenseOutput
    innovation: Innovation
    d_hat: np.ndarray
    sigma: np.ndarray
    safe_stop: bool = False
    scores: dict[str, np.ndarray] = field(default_factory=dict)


class Pipeline:
    def __init__(self, cfg: ProjectConfig, defenses: tuple[str, ...] = (), *,
                 stop_at_estimated_goal: bool = True,
                 range_estimator: str = "kalman") -> None:
        """Build navigation from the project config and enabled defense names.

        Set stop_at_estimated_goal to False when the caller checks arrival
        independently of the odometry pose passed to the pipeline. The median
        and oracle modes are no-defense comparison baselines.
        """
        for d in defenses:
            if d not in KNOWN_DEFENSES:
                raise ValueError(f"unknown defense {d!r}; choose from {KNOWN_DEFENSES}")
        if range_estimator not in ("kalman", "median", "oracle"):
            raise ValueError(f"unknown range estimator {range_estimator!r}")
        if defenses and range_estimator != "kalman":
            raise ValueError("comparison baselines require defenses to be disabled")
        self.range_estimator = range_estimator
        self._range_history: deque[np.ndarray] = deque(maxlen=MEDIAN_WINDOW_FRAMES)
        self.cfg = cfg
        self.defenses = tuple(defenses)
        J = cfg.robot.sector_count
        self.phi = cfg.sector_table.bearings

        cal = cfg.calibration
        self.kf = SectorKalmanFilter(
            R=cal.R,
            Q=cal.q_per_step,
            n_sectors=J,
            d_min=max(0.05, cfg.robot.robot_radius * 0.5),
            init_n0=cal.init_n0,
        )
        self.nis = NISGate(alpha=cal.nis_alpha, threshold=cal.nis_threshold)
        self.window = WindowedClosingTest(
            m=cal.window_m,
            R=float(cal.R(1.0)),
            Q=cal.q_per_step,
            tau=cal.window_tau,
            n_sectors=J,
        )
        self.ground = GroundPlaneCheck(
            camera_height_m=cfg.robot.camera_height_m,
            intrinsics=cfg.robot.intrinsics(),
            threshold=cal.ground_threshold,
            z_far=cal.ground_z_far,
        )
        self.student_t = StudentTDefense()
        self.policy = ResponsePolicy(
            n_stop=cfg.robot.policy.n_stop,
            m_clear=cfg.robot.policy.m_clear,
            v_max=cfg.robot.policy.v_max,
            decel=cfg.robot.policy.decel,
            d_safe=cfg.robot.policy.d_safe,
            sigma_k=cfg.robot.policy.sigma_k,
        )
        self.planner = ReactivePlanner(
            cfg.robot.planner,
            robot_radius=cfg.robot.robot_radius,
            max_range=cfg.robot.max_range,
            bearings=self.phi,
            stop_at_estimated_goal=stop_at_estimated_goal,
        )
        self._warned_no_depth = False

    # ------------------------------------------------------------------ #
    def reset(self) -> None:
        """Clear estimator, defense, and planner state for a new episode."""
        self._range_history.clear()
        self.planner.reset()
        self.kf.reset()
        self.window.reset()
        self.policy.reset()
        self._warned_no_depth = False

    # ------------------------------------------------------------------ #
    def step(self, obs: Observation, pose: Pose, goal: tuple[float, float],
             u: float, yaw_delta: float,
             depth: np.ndarray | None = None) -> PipelineOutput:
        J = obs.count
        phi = self.phi
        if phi.shape[0] != J:
            raise ValueError(f"observation has {J} sectors, config has {phi.shape[0]}")

        # 1. predict ---------------------------------------------------- #
        use_kalman = self.range_estimator == "kalman"
        if use_kalman:
            self.kf.predict(u=u, phi=phi, yaw_delta=yaw_delta)
        d_prior = self.kf.d_hat
        sigma_prior = self.kf.sigma

        # 2. innovations and defense flags ------------------------------ #
        innov = self.kf.innovate(obs.ranges, obs.valid)
        flags = np.zeros(J, dtype=bool)
        scores: dict[str, np.ndarray] = {}

        if "nis" in self.defenses:
            nis_flags, nis = self.nis(innov.r, innov.S)
            nis_flags = np.asarray(nis_flags, dtype=bool) & obs.valid
            flags |= nis_flags
            scores["nis"] = np.asarray(nis, dtype=np.float64)

        if "student_t" in self.defenses:
            w = np.asarray(self.student_t.weight(innov.r, innov.S), dtype=np.float64)
            st_flags = np.isfinite(w) & (w < self.student_t.w_min) & obs.valid
            flags |= st_flags
            scores["student_t_weight"] = w

        if "temporal" in self.defenses:
            temporal_scores = self.window.score_step(obs.ranges, obs.valid, u, phi, yaw=pose.theta)
            flags |= temporal_scores > self.window.tau
            scores["temporal"] = temporal_scores

        if "ground" in self.defenses:
            if depth is None:
                if not self._warned_no_depth:
                    LOG.warning("ground-plane defense requested but no depth map supplied")
                    self._warned_no_depth = True
            else:
                g_score = self.ground.score(depth)
                if np.isfinite(g_score):
                    scores["ground_rel_error"] = np.array([g_score])
                    if g_score > self.ground.threshold:
                        flags[:] = True  # global, not sector-specific

        # 3. shared response policy ------------------------------------- #
        policy_cmd, exclude = self.policy.step(
            flags, d_prior, sigma_prior,
            d_safe=self.cfg.robot.policy.d_safe,
            decel=self.cfg.robot.policy.decel,
        )

        # 4. filter update, excluding flagged sectors ------------------- #
        if use_kalman:
            self.kf.update(obs.ranges, obs.valid, exclude=exclude)
            self.kf.inflate((~obs.valid) | exclude)

        # 5. plan on the filtered estimate (odometry-propagated when excluded) #
        accepted_ranges = np.where(obs.valid & ~exclude, obs.ranges, np.nan)
        estimated_ranges = self.kf.d_hat
        if self.range_estimator == "median":
            self._range_history.append(accepted_ranges)
            estimated_ranges = accepted_ranges.copy()
            observed_sectors = np.isfinite(accepted_ranges)
            if np.any(observed_sectors):
                # Restrict the median to sectors observed in this frame.
                history = np.stack(self._range_history)[:, observed_sectors]
                estimated_ranges[observed_sectors] = np.nanmedian(history, axis=0)
        elif self.range_estimator == "oracle":
            estimated_ranges = accepted_ranges
        nav_ranges = np.where(np.isfinite(estimated_ranges), estimated_ranges, accepted_ranges)
        nav_valid = np.isfinite(nav_ranges)
        if np.any(exclude) and not np.any(nav_valid) and not policy_cmd.stop:
            policy_cmd = Command(v=0.0, w=0.0, reason="no_trusted_ranges")
        command = self.planner.step(
            pose, goal, nav_ranges, nav_valid, policy_cmd,
            raw_ranges=np.where(obs.valid, obs.ranges, np.nan), bearings=self.phi, travel=u,
        )

        return PipelineOutput(
            command=command,
            defense=DefenseOutput(flags=flags, exclude=exclude, scores=scores),
            innovation=innov,
            d_hat=estimated_ranges,
            sigma=self.kf.sigma,
            safe_stop=self.policy.safe_stop,
            scores=scores,
        )


def build_pipeline(cfg: ProjectConfig, defenses: tuple[str, ...] = ()) -> Pipeline:
    return Pipeline(cfg, defenses)
