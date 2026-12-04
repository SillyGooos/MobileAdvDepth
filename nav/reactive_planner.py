"""Reactive local planner: goal attraction + committed gap steering.

When the forward clearance drops below ``d_avoid`` the planner commits to a
side (the one with more room), drives at ``avoid_angle_deg`` for at least
``avoid_commit_m`` metres, and only then re-evaluates.  The commit prevents the
left/right oscillation of a symmetric potential field.

The avoidance term consumes the **filtered** ranges (``d_hat``), so when a
defense excludes a corrupted measurement the estimate is still propagated by
odometry and the robot keeps a safe distance.  Raw ranges are used for the
last-resort hard stop and for choosing an escape direction.
"""

from __future__ import annotations

import numpy as np

from common.configuration_loader import PlannerConfig
from common.shared_data_contracts import Command, Pose


def wrap_angle(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


class ReactivePlanner:
    def __init__(self, cfg: PlannerConfig, robot_radius: float = 0.25,
                 max_range: float = 8.0, bearings: np.ndarray | None = None, *,
                 stop_at_estimated_goal: bool = True) -> None:
        """Configure the planner and whether its pose estimate can end navigation.

        Simulated trials can disable the estimated goal stop when the backend
        checks arrival independently. Obstacle and policy stops still apply.
        """
        self.stop_at_estimated_goal = stop_at_estimated_goal
        self.cfg = cfg
        self.robot_radius = float(robot_radius)
        self.max_range = float(max_range)
        self.bearings = None if bearings is None else np.asarray(bearings, float)
        self.avoid_angle = float(np.deg2rad(cfg.avoid_angle_deg))
        self._avoid_dir = 0            # +1 left, -1 right, 0 none
        self._avoid_left = 0.0         # committed distance remaining (m)
        self._avoid_heading: float | None = None
        self._last_dir = 0             # remember the side across re-triggers

    def reset(self) -> None:
        self._avoid_dir = 0
        self._avoid_left = 0.0
        self._avoid_heading = None
        self._last_dir = 0

    # ------------------------------------------------------------------ #
    def _clearance_at(self, heading: float, pose: Pose, ranges: np.ndarray,
                      valid: np.ndarray, phi: np.ndarray) -> float:
        rel = wrap_angle(heading - pose.theta)
        idx = int(np.argmin(np.abs(phi - (-rel))))
        if valid[idx]:
            return float(ranges[idx])
        return self.max_range

    def _turn_toward_open(self, pose: Pose, ranges: np.ndarray,
                          valid: np.ndarray, phi: np.ndarray) -> float:
        if not np.any(valid):
            return 0.0
        j = int(np.argmax(np.where(valid, ranges, -np.inf)))
        desired = pose.theta - float(phi[j])
        return float(np.clip(self.cfg.k_w * wrap_angle(desired - pose.theta),
                             -self.cfg.w_max, self.cfg.w_max))

    # ------------------------------------------------------------------ #
    def step(self, pose: Pose, goal: tuple[float, float],
             ranges: np.ndarray, valid: np.ndarray,
             policy_cmd: Command | None = None,
             raw_ranges: np.ndarray | None = None,
             bearings: np.ndarray | None = None,
             travel: float = 0.0) -> Command:
        ranges = np.asarray(ranges, dtype=np.float64).reshape(-1)
        valid = np.asarray(valid, dtype=bool).reshape(-1) & np.isfinite(ranges)
        raw = None
        if raw_ranges is not None:
            raw = np.asarray(raw_ranges, dtype=np.float64).reshape(-1)
            raw_valid = np.isfinite(raw)
        else:
            raw_valid = valid
        phi = bearings if bearings is not None else self.bearings
        if phi is None:
            phi = np.zeros_like(ranges)
        phi = np.asarray(phi, dtype=np.float64)
        width = float(np.mean(np.abs(np.diff(phi)))) if phi.size > 1 else 0.5

        if policy_cmd is not None and policy_cmd.stop:
            return Command(v=0.0, w=0.0, stop=True, reason=policy_cmd.reason)

        # last-resort hard stop: stop translating, keep rotating to escape
        if raw is not None and np.any(raw_valid & (raw < self.cfg.d_hard_stop)):
            w = self._turn_toward_open(pose, raw, raw_valid, phi)
            return Command(v=0.0, w=w, stop=False, reason="hard_stop")

        dx = float(goal[0]) - pose.x
        dy = float(goal[1]) - pose.y
        dist = float(np.hypot(dx, dy))
        if self.stop_at_estimated_goal and dist <= self.cfg.goal_radius:
            return Command(v=0.0, w=0.0, stop=True, reason="goal")

        goal_bearing = float(np.arctan2(dy, dx))
        goal_rel = wrap_angle(goal_bearing - pose.theta)
        goal_clear = self._clearance_at(goal_bearing, pose, ranges, valid, phi)

        fwd = valid & (np.abs(phi) <= max(2.0 * width, 0.15))
        left = valid & (phi < -0.5 * width)
        right = valid & (phi > 0.5 * width)
        fwd_clear = float(np.min(ranges[fwd])) if np.any(fwd) else self.max_range
        left_clear = float(np.min(ranges[left])) if np.any(left) else self.max_range
        right_clear = float(np.min(ranges[right])) if np.any(right) else self.max_range

        # --- committed side selection ---------------------------------- #
        self._avoid_left = max(0.0, self._avoid_left - max(0.0, travel))
        if self._avoid_dir != 0:
            side_clear = left_clear if self._avoid_dir > 0 else right_clear
            if side_clear < self.cfg.d_hard_stop + 0.15:
                self._avoid_dir = -self._avoid_dir
                self._last_dir = self._avoid_dir
                self._avoid_heading = pose.theta + self._avoid_dir * self.avoid_angle
                self._avoid_left = self.cfg.avoid_commit_m
            elif self._avoid_left <= 0.0 and fwd_clear > self.cfg.d_avoid:
                self._avoid_dir = 0
                self._avoid_heading = None

        # do not detour around the end wall if the goal is reachable first
        goal_reachable = dist <= fwd_clear - self.cfg.goal_radius
        if self._avoid_dir == 0 and fwd_clear < self.cfg.d_avoid and not goal_reachable:
            if self._last_dir != 0:
                d = self._last_dir
                side_clear = left_clear if d > 0 else right_clear
                if side_clear < self.cfg.d_hard_stop + 0.15:
                    d = -d
            else:
                d = 1 if left_clear + self.cfg.side_bias >= right_clear else -1
            self._avoid_dir = d
            self._last_dir = d
            self._avoid_heading = pose.theta + d * self.avoid_angle
            self._avoid_left = self.cfg.avoid_commit_m

        if self._avoid_dir != 0 and self._avoid_heading is not None:
            desired = self._avoid_heading
            clear_ahead = self._clearance_at(desired, pose, ranges, valid, phi)
        else:
            desired = goal_bearing
            clear_ahead = goal_clear

        angle_err = wrap_angle(desired - pose.theta)
        w = float(np.clip(self.cfg.k_w * angle_err, -self.cfg.w_max, self.cfg.w_max))

        v_cap = self.cfg.v_max
        if policy_cmd is not None:
            v_cap = min(v_cap, max(0.0, policy_cmd.v))
        v = min(v_cap, self.cfg.k_v * dist)
        v = min(v, max(0.0, self.cfg.k_obs * (clear_ahead - self.cfg.d_hard_stop)))
        if abs(angle_err) > np.pi / 2:
            v = 0.0
        reason = policy_cmd.reason if policy_cmd is not None else ""
        return Command(v=float(max(0.0, v)), w=w, stop=False, reason=reason)
