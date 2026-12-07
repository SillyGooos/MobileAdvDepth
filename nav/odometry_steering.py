"""Track a camera-selected avoidance heading using wheel odometry."""

from common.configuration_loader import PlannerConfig
from common.shared_data_contracts import Command
from nav.reactive_planner import AVOIDANCE_ALIGNMENT_RAD, wrap_angle

SETTLED_YAW_RATE_RAD_S = 0.10
MAX_DEPTH_GUIDANCE_AGE_S = 1.5
MAX_ODOMETRY_AGE_S = 0.25


def track_avoidance_heading(
    command: Command,
    planner: PlannerConfig,
    yaw_rad: float,
    yaw_rate_rad_s: float,
    guidance_age_s: float,
    odometry_age_s: float,
) -> Command:
    """Update steering from fresh odometry and stop when either input is stale."""
    if guidance_age_s > MAX_DEPTH_GUIDANCE_AGE_S or odometry_age_s > MAX_ODOMETRY_AGE_S:
        return Command(v=0.0, w=0.0, stop=True, reason="steering_input_stale")
    if command.stop or command.avoidance_heading_rad is None:
        return command

    heading_error_rad = wrap_angle(command.avoidance_heading_rad - yaw_rad)
    aligned = abs(heading_error_rad) <= AVOIDANCE_ALIGNMENT_RAD
    settled = aligned and abs(yaw_rate_rad_s) <= SETTLED_YAW_RATE_RAD_S
    angular_speed_rad_s = 0.0 if aligned else max(
        -planner.w_max, min(planner.w_max, planner.k_w * heading_error_rad),
    )
    return Command(
        v=command.v if settled else 0.0,
        w=angular_speed_rad_s,
        reason=command.reason if settled else "odometry_align",
        avoidance_turn_active=not settled,
        avoidance_heading_rad=command.avoidance_heading_rad,
    )
