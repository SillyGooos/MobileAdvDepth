"""Backend protocol shared by the proxy and Gazebo simulators."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from common.typescommon.shared_data_contracts import Command, Condition, Observation, Pose, StepInfo


@runtime_checkable
class Backend(Protocol):
    """A simulator that produces observations and consumes commands."""

    name: str

    def reset(self, condition: Condition, seed: int) -> None:
        ...

    def observe(self) -> Observation:
        ...

    def step(self, cmd: Command) -> StepInfo:
        ...

    def close(self) -> None:
        ...

    # Optional attributes used by the runner / pipeline
    # odom_pose: Pose
    # goal: tuple[float, float]
    # dt: float
    # last_u: float
    # last_yaw_delta: float
