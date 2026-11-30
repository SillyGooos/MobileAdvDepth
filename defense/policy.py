"""Common response policy triggered by any defense flag.

The policy is identical for NIS gate, temporal/geometric test, Student-t,
disagreement, etc.
"""

from typing import Optional


class ResponsePolicy:
    """Common response policy triggered by any defense flag."""

    def __init__(self,
                 stop_after_n_steps: int = 5,
                 max_speed: float = 0.5,
                 deceleration: float = 0.8):
        """
        Args:
            stop_after_n_steps: consecutive flagged steps before full stop.
            max_speed: maximum commanded speed (m/s).
            deceleration: max deceleration (m/s^2) applied when slowing down.
        """
        self.stop_after_n_steps = stop_after_n_steps
        self.max_speed = max_speed
        self.deceleration = deceleration
        self.consecutive_flags = 0

    def process_flag(self, flagged: bool) -> Optional[float]:
        """Update internal state and return the commanded speed.

        Args:
            flagged: True if current step is flagged by a defense.

        Returns:
            commanded speed (m/s) for this step, or None if no command.
        """
        if flagged:
            self.consecutive_flags += 1
            if self.consecutive_flags >= self.stop_after_n_steps:
                # Full stop
                return 0.0
            # Limit speed to avoid collision
            return min(self.max_speed, self.max_speed - self.deceleration)
        else:
            self.consecutive_flags = 0
            return None

    def reset(self) -> None:
        """Reset flag counter (e.g., after a safe stop)."""
        self.consecutive_flags = 0