"""Guard forward commands using a fresh planar scan in the robot frame.

Used by the Gazebo evaluator after the depth-navigation pipeline. Scan angles
are positive to the robot's left and all distances are metres.
"""

import numpy as np

from common.shared_data_contracts import Command


def guard_forward_motion(
    command: Command,
    scan_ranges: np.ndarray,
    angle_min: float,
    angle_increment: float,
    range_min: float,
    range_max: float,
    *,
    corridor_half_width_m: float,
    stop_distance_m: float,
) -> Command:
    """Veto forward travel when a scan return lies in the robot's path.

    Scan geometry is relative to the robot center. The caller can latch the veto for
    the rest of a trial. Existing stop commands retain priority.
    """
    if command.stop or command.v <= 0:
        return command
    ranges = np.asarray(scan_ranges)
    angles = angle_min + angle_increment * np.arange(ranges.size)
    valid = np.isfinite(ranges) & (ranges >= range_min) & (ranges <= range_max)
    forward_m = ranges[valid] * np.cos(angles[valid])
    lateral_m = ranges[valid] * np.sin(angles[valid])
    blocked = ((forward_m >= 0) & (forward_m <= stop_distance_m)
               & (np.abs(lateral_m) <= corridor_half_width_m))
    if not np.any(blocked):
        return command
    return Command(v=0.0, w=0.0, stop=True, reason="lidar_guard")
