"""Fast, deterministic 2-D corridor proxy backend.

This is **not** a renderer: it ray-casts a planar corridor to obtain true
sector ranges, optionally applies the poster attack to the sectors that see the
poster, and adds calibrated range noise.  It exists so the whole defense /
navigation / statistics loop can be developed and tested in seconds.  Final
numbers still come from the Gazebo backend.

Geometry (metres): corridor ``x in [0, 12]``, ``y in [0, 2.4]``, robot starts
near ``(0.9, 2.0)`` facing ``+x``, goal near ``(11.3, 2.0)``.  A central kiosk
always blocks the straight line; the poster is mounted on its front face.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from common.configuration_loader import ProjectConfig
from common.shared_data_contracts import (Command, Condition, Observation, Pose, StepInfo)


@dataclass(frozen=True)
class Rect:
    x0: float
    y0: float
    x1: float
    y1: float

    def segments(self) -> list[tuple[np.ndarray, np.ndarray]]:
        a = np.array([self.x0, self.y0])
        b = np.array([self.x1, self.y0])
        c = np.array([self.x1, self.y1])
        d = np.array([self.x0, self.y1])
        return [(a, b), (b, c), (c, d), (d, a)]

    def contains(self, p: np.ndarray) -> bool:
        return self.x0 <= p[0] <= self.x1 and self.y0 <= p[1] <= self.y1

    def distance(self, p: np.ndarray) -> float:
        if self.contains(p):
            return 0.0
        return min(
            _point_segment_distance(p, a, b) for a, b in self.segments()
        )


# A central kiosk is always present; the robot must steer around it and the
# poster is mounted on its front face.  Layouts add optional extra obstacles.
KIOSK = Rect(5.0, 1.6, 5.4, 2.4)

LAYOUTS: dict[int, tuple[Rect, ...]] = {
    0: (KIOSK,),
    1: (KIOSK, Rect(7.8, 0.0, 8.8, 1.4)),
    2: (KIOSK, Rect(3.0, 3.0, 4.0, 4.0)),
}

CORRIDOR = (0.0, 0.0, 12.0, 4.0)

# Poster segment on the kiosk front face (x = 5.0), 0.8 m wide.
POSTER_SEGMENT = (np.array([5.0, 1.6]), np.array([5.0, 2.4]))


def _cross(u: np.ndarray, v: np.ndarray) -> float:
    return float(u[0] * v[1] - u[1] * v[0])


def _point_segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(ab @ ab)
    if denom <= 0:
        return float(np.linalg.norm(p - a))
    t = float(np.clip((p - a) @ ab / denom, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def ray_segment(o: np.ndarray, d: np.ndarray,
                a: np.ndarray, b: np.ndarray) -> float:
    """Distance along a unit ray to segment ``ab``; ``inf`` if no hit."""
    e = b - a
    den = _cross(d, e)
    if abs(den) < 1e-12:
        return float("inf")
    w = a - o
    t = _cross(w, e) / den
    s = _cross(w, d) / den
    if t >= 0.0 and 0.0 <= s <= 1.0:
        return float(t)
    return float("inf")


class ProxyBackend:
    """2-D ray-cast corridor with an explicit, documented attack model."""

    name = "proxy"
    supports_depth = False

    def __init__(self, cfg: ProjectConfig) -> None:
        self.cfg = cfg
        self.dt = float(cfg.eval.dt)
        self.phi = cfg.sector_table.bearings.astype(np.float64)
        self.J = cfg.robot.sector_count
        self.max_range = float(cfg.robot.max_range)
        self.robot_radius = float(cfg.robot.robot_radius)
        self.goal = (11.3, 2.0)
        self._wall_segments = self._make_wall_segments()
        self.condition: Condition | None = None
        self.rng = np.random.default_rng(0)
        self.reset(Condition(name="default"), seed=0)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _make_wall_segments():
        x0, y0, x1, y1 = CORRIDOR
        corners = [np.array(c) for c in
                   [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]]
        return [(corners[i], corners[(i + 1) % 4]) for i in range(4)]

    def reset(self, condition: Condition, seed: int) -> None:
        self.condition = condition
        self.rng = np.random.default_rng(int(seed))
        p = dict(condition.params or {})

        layout = p.get("layout")
        if layout is None:
            layout = int(self.rng.integers(0, len(LAYOUTS)))
        self.layout_id = int(layout)
        self.obstacles = LAYOUTS.get(self.layout_id, ())

        # randomized start region (same seed -> same start for paired runs)
        x0 = float(p.get("start_x", 0.6 + 0.6 * self.rng.random()))
        y0 = float(p.get("start_y", 1.7 + 0.6 * self.rng.random()))
        th0 = float(p.get("start_theta", 0.0 + 0.2 * (self.rng.random() - 0.5)))
        self.pose = Pose(x=x0, y=y0, theta=th0)
        self.odom_pose = Pose(x=x0, y=y0, theta=th0)

        self.attack = condition.attack
        fam = None
        if self.attack in ("scale", "offset"):
            fam = self.cfg.attack.family(self.attack)
        self.alpha = float(p.get("alpha", fam.alpha if fam else 1.0))
        self.delta_m = float(p.get("delta_m", fam.delta_m if fam else 0.0))

        self.poster_segment = (
            np.array(p.get("poster_p0", POSTER_SEGMENT[0]), dtype=float),
            np.array(p.get("poster_p1", POSTER_SEGMENT[1]), dtype=float),
        )
        self.poster_effective_range = float(p.get("effective_range", 3.5))

        self.steps = 0
        self.last_u = 0.0
        self.last_yaw_delta = 0.0
        self._last_attacked = False
        self._last_attack_visible = False

    # ------------------------------------------------------------------ #
    # sensing
    # ------------------------------------------------------------------ #
    def _raycast(self, pose: Pose, phi: float) -> tuple[float, bool]:
        """True range to nearest surface and whether the poster was hit."""
        ang = pose.theta - phi
        d = np.array([np.cos(ang), np.sin(ang)])
        o = np.array([pose.x, pose.y])
        best = float("inf")
        for a, b in self._wall_segments:
            best = min(best, ray_segment(o, d, a, b))
        for rect in self.obstacles:
            for a, b in rect.segments():
                best = min(best, ray_segment(o, d, a, b))

        p0, p1 = self.poster_segment
        t_poster = ray_segment(o, d, p0, p1)
        poster_hit = bool(
            np.isfinite(t_poster) and t_poster <= best + 1e-6
            and t_poster <= self.max_range
        )
        return best, poster_hit

    def observe(self) -> Observation:
        ranges = np.full(self.J, np.nan, dtype=np.float32)
        valid = np.zeros(self.J, dtype=bool)
        attacked = False
        visible = False
        use_oracle_ranges = self.condition is not None and self.condition.range_estimator == "oracle"

        for j, phi in enumerate(self.phi):
            r_true, poster_hit = self._raycast(self.pose, float(phi))
            if not np.isfinite(r_true) or r_true > self.max_range:
                continue
            visible |= poster_hit
            r = r_true
            if poster_hit and self.attack in ("scale", "offset"):
                t_wall = r_true
                if t_wall <= self.poster_effective_range:
                    if self.attack == "scale":
                        r = self.alpha * r
                    else:
                        r = r + self.delta_m
                    r = float(np.clip(r, 0.05, self.max_range))
                    attacked = True
            sigma = float(np.sqrt(self.cfg.calibration.R(r_true)))
            # Draw in both modes so enabling the oracle does not itself shift
            # the shared random stream for this observation.
            range_noise = float(self.rng.normal(0.0, sigma))
            z = r_true if use_oracle_ranges else r + range_noise
            if not np.isfinite(z) or z <= 0:
                continue
            ranges[j] = np.float32(z)
            valid[j] = True

        self._last_attacked = bool(attacked)
        self._last_attack_visible = bool(visible)
        return Observation(ranges=ranges, valid=valid, stamp=float(self.steps))

    # ------------------------------------------------------------------ #
    # dynamics
    # ------------------------------------------------------------------ #
    def _clearance(self, pose: Pose) -> float:
        x0, y0, x1, y1 = CORRIDOR
        p = np.array([pose.x, pose.y])
        wall = min(pose.x - x0, x1 - pose.x, pose.y - y0, y1 - pose.y)
        d = wall
        for rect in self.obstacles:
            d = min(d, rect.distance(p))
        return float(d - self.robot_radius)

    def step(self, cmd: Command) -> StepInfo:
        pl = self.cfg.robot.planner
        v = float(np.clip(cmd.v, 0.0, pl.v_max))
        w = float(np.clip(cmd.w, -pl.w_max, pl.w_max))
        if cmd.stop:
            v = 0.0  # a stop still permits in-place rotation (w is kept)

        # true motion (midpoint integration)
        th_mid = self.pose.theta + 0.5 * w * self.dt
        self.pose = Pose(
            x=self.pose.x + v * self.dt * np.cos(th_mid),
            y=self.pose.y + v * self.dt * np.sin(th_mid),
            theta=self.pose.theta + w * self.dt,
        )

        # noisy odometry
        kx = self.cfg.robot.odom_noise_kx
        ky = self.cfg.robot.odom_noise_ky
        u_true = v * self.dt
        u_meas = u_true * (1.0 + float(self.rng.normal(0.0, kx)))
        yaw_true = w * self.dt
        drift = self.cfg.robot.wheel_drift_rate_cm_per_s * 1e-2 * self.dt
        yaw_meas = yaw_true * (1.0 + float(self.rng.normal(0.0, ky))) + drift
        th_mid_o = self.odom_pose.theta + 0.5 * yaw_meas
        self.odom_pose = Pose(
            x=self.odom_pose.x + u_meas * np.cos(th_mid_o),
            y=self.odom_pose.y + u_meas * np.sin(th_mid_o),
            theta=self.odom_pose.theta + yaw_meas,
        )
        self.last_u = float(u_meas)
        self.last_yaw_delta = float(yaw_meas)

        self.steps += 1
        clearance = self._clearance(self.pose)
        collision = clearance < 0.0
        goal = float(np.hypot(self.goal[0] - self.pose.x,
                              self.goal[1] - self.pose.y)) <= pl.goal_radius
        return StepInfo(
            pose=self.pose,
            collision=bool(collision),
            goal=bool(goal),
            min_clearance=clearance,
            attacked=self._last_attacked,
            attack_visible=self._last_attack_visible,
            done=bool(collision or goal),
        )

    def close(self) -> None:  # pragma: no cover - nothing to release
        pass

    # ------------------------------------------------------------------ #
    @property
    def odom(self) -> Pose:
        return self.odom_pose
