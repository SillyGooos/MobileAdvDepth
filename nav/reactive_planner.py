"""Reactive local planner: goal attraction + committed gap steering.

When the forward clearance drops below ``d_avoid`` the planner commits to a
side (the one with more room), drives at ``avoid_angle_deg`` for at least
``avoid_commit_m`` metres, and only then re-evaluates.  The commit prevents the
left/right oscillation of a symmetric potential field.

The avoidance term consumes the **filtered** ranges (``d_hat``), so when a
defense excludes a corrupted measurement the estimate is still propagated by
odometry and the robot keeps a safe distance.  Raw ranges are used for the
last-resort hard stop and for choosing an escape direction. The robot turns in
place until the immediate obstruction clears, then briefly keeps steering away
as it resumes motion.
"""

from __future__ import annotations

import numpy as np

from common.configuration_loader import PlannerConfig
from common.shared_data_contracts import Command, Pose


AVOIDANCE_ALIGNMENT_RAD = np.deg2rad(3.0)


def wrap_angle(angle_rad: float) -> float:
    """Return the equivalent angle in radians in the interval [-pi, pi)."""
    return float((angle_rad + np.pi) % (2.0 * np.pi) - np.pi)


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
        self._escape_direction = 0
        self._scanning_for_goal = False

    def reset(self) -> None:
        """Clear committed avoidance and hard-stop steering between episodes."""
        self._avoid_dir = 0
        self._avoid_left = 0.0
        self._avoid_heading = None
        self._last_dir = 0
        self._escape_direction = 0
        self._scanning_for_goal = False

    # ------------------------------------------------------------------ #
    def _clearance_at(self, heading: float, pose: Pose, ranges: np.ndarray,
                      valid: np.ndarray, phi: np.ndarray) -> float:
        rel = wrap_angle(heading - pose.theta)
        idx = int(np.argmin(np.abs(phi - (-rel))))
        if valid[idx]:
            return float(ranges[idx])
        return self.max_range

    def _choose_escape_direction(
        self, ranges: np.ndarray, blocked: np.ndarray, bearings: np.ndarray,
    ) -> int:
        """Choose a turn away from the nearest blocked ray.

        Bearings are positive to the robot's right. For a centered obstacle,
        choose the side of the longest valid ray.
        """
        nearest_sector = int(np.argmin(np.where(blocked, ranges, np.inf)))
        turn_bearing = bearings[nearest_sector]
        if abs(turn_bearing) <= np.finfo(float).eps:
            open_sector = int(np.argmax(np.where(np.isfinite(ranges), ranges, -np.inf)))
            turn_bearing = -bearings[open_sector]
        return 1 if turn_bearing >= 0 else -1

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

        # Stay stopped while any valid raw range violates the safety limit.
        if raw is not None:
            blocked = raw_valid & (raw < self.cfg.d_hard_stop)
            if np.any(blocked):
                if self._escape_direction == 0:
                    self._escape_direction = self._choose_escape_direction(raw, blocked, phi)
                return Command(
                    v=0.0, w=self._escape_direction * self.cfg.w_max, reason="hard_stop",
                )
        if self._escape_direction:
            # Keep turning gently away as motion resumes so the old
            # avoidance heading cannot immediately lead back into the obstacle.
            self._avoid_dir = self._escape_direction
            self._last_dir = self._escape_direction
            self._avoid_heading = pose.theta + self._escape_direction * self.avoid_angle / 2
            self._avoid_left = self.robot_radius
            self._escape_direction = 0

        dx = float(goal[0]) - pose.x
        dy = float(goal[1]) - pose.y
        dist = float(np.hypot(dx, dy))
        if self.stop_at_estimated_goal and dist <= self.cfg.goal_radius:
            return Command(v=0.0, w=0.0, stop=True, reason="goal")

        goal_bearing = float(np.arctan2(dy, dx))
        goal_clear = self._clearance_at(goal_bearing, pose, ranges, valid, phi)

        fwd = valid & (np.abs(phi) <= max(2.0 * width, 0.15))
        left = valid & (phi < -0.5 * width)
        right = valid & (phi > 0.5 * width)
        fwd_clear = float(np.min(ranges[fwd])) if np.any(fwd) else self.max_range
        left_clear = float(np.min(ranges[left])) if np.any(left) else self.max_range
        right_clear = float(np.min(ranges[right])) if np.any(right) else self.max_range

        goal_heading_error = wrap_angle(goal_bearing - pose.theta)
        goal_visible = bool(np.min(phi) <= -goal_heading_error <= np.max(phi))
        can_resume_goal = False
        if self.cfg.avoid_exit_on_clear_goal and (
            self.cfg.avoid_goal_exit_clearance_m is None or self._last_dir != 0
        ):
            if goal_visible:
                goal_sector = int(np.argmin(np.abs(phi + goal_heading_error)))
                goal_sectors = slice(max(0, goal_sector - 1), goal_sector + 2)
                exit_clearance = self.cfg.avoid_goal_exit_clearance_m
                if exit_clearance is None:
                    exit_clearance = self.cfg.d_avoid
                clear_distance = min(exit_clearance, dist + self.cfg.goal_radius)
                current_ranges = raw if raw is not None else ranges
                can_resume_goal = bool(
                    np.all(valid[goal_sectors])
                    and np.all(ranges[goal_sectors] > clear_distance)
                    and np.all(np.isfinite(current_ranges[goal_sectors]))
                    and np.all(current_ranges[goal_sectors] > clear_distance)
                )

        # --- committed side selection ---------------------------------- #
        self._avoid_left = max(0.0, self._avoid_left - max(0.0, travel))
        if (self.cfg.avoid_scan_for_goal and self._avoid_dir != 0
                and self._avoid_left <= 0.0 and not goal_visible):
            self._scanning_for_goal = True
        if self._scanning_for_goal:
            if abs(goal_heading_error) > AVOIDANCE_ALIGNMENT_RAD or not can_resume_goal:
                return Command(
                    v=0.0, w=float(np.clip(self.cfg.k_w * goal_heading_error,
                                           -self.cfg.w_max, self.cfg.w_max)),
                    reason="scan_for_goal", avoidance_heading_rad=goal_bearing,
                    avoidance_turn_active=abs(goal_heading_error) > AVOIDANCE_ALIGNMENT_RAD,
                )
            self._scanning_for_goal = False
            self._avoid_dir = 0
            self._avoid_heading = None

        if self._avoid_dir != 0:
            side_clear = left_clear if self._avoid_dir > 0 else right_clear
            if side_clear < self.cfg.d_hard_stop + 0.15:
                self._avoid_dir = -self._avoid_dir
                self._last_dir = self._avoid_dir
                self._avoid_heading = pose.theta + self._avoid_dir * self.avoid_angle
                self._avoid_left = self.cfg.avoid_commit_m
            elif self._avoid_left <= 0.0 and (can_resume_goal or fwd_clear > self.cfg.d_avoid):
                self._avoid_dir = 0
                self._avoid_heading = None

        # do not detour around the end wall if the goal is reachable first
        goal_reachable = dist <= fwd_clear - self.cfg.goal_radius
        if (self._avoid_dir == 0 and fwd_clear < self.cfg.d_avoid
                and not goal_reachable and not can_resume_goal):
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

        avoiding = self._avoid_dir != 0 and self._avoid_heading is not None
        if avoiding:
            desired = self._avoid_heading
            clear_ahead = self._clearance_at(desired, pose, ranges, valid, phi)
        else:
            desired = goal_bearing
            clear_ahead = goal_clear

        angle_err = wrap_angle(desired - pose.theta)
        w = float(np.clip(self.cfg.k_w * angle_err, -self.cfg.w_max, self.cfg.w_max))

        avoidance_turn_active = avoiding and abs(angle_err) > AVOIDANCE_ALIGNMENT_RAD
        v_cap = self.cfg.v_max
        if avoidance_turn_active and self.cfg.avoid_turn_v_max is not None:
            v_cap = min(v_cap, self.cfg.avoid_turn_v_max)
        if policy_cmd is not None:
            v_cap = min(v_cap, max(0.0, policy_cmd.v))
        v = min(v_cap, self.cfg.k_v * dist)
        v = min(v, max(0.0, self.cfg.k_obs * (clear_ahead - self.cfg.d_hard_stop)))
        if abs(angle_err) > np.pi / 2:
            v = 0.0
        reason = policy_cmd.reason if policy_cmd is not None else ""
        return Command(
            v=float(max(0.0, v)), w=w, reason=reason,
            avoidance_turn_active=bool(avoidance_turn_active),
            avoidance_heading_rad=self._avoid_heading if avoiding else None,
        )
