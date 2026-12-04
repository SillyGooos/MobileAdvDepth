"""Experimental condition matrix.

A :class:`~common.types.Condition` is one cell of the experiment.  Conditions
are built from the same seeds so that clean/attacked and defense/no-defense
runs are paired.
"""

from __future__ import annotations

from common.shared_data_contracts import Condition


def _mk(attack: str, defenses: tuple[str, ...], backend: str) -> Condition:
    dname = "+".join(defenses) if defenses else "none"
    if attack == "none":
        name = "clean" if not defenses else f"clean__{dname}"
    else:
        name = f"{attack}__{dname}"
    return Condition(name=name, attack=attack,
                     defenses=defenses, backend=backend)


def core_conditions(backend: str = "proxy") -> list[Condition]:
    """The core matrix: clean false alarms + both attacks x core defenses."""
    defense_sets: list[tuple[str, ...]] = [
        (),
        ("nis",),
        ("temporal",),
        ("nis", "temporal"),
    ]
    conditions: list[Condition] = []
    for defenses in defense_sets:
        conditions.append(_mk("none", defenses, backend))
    for attack in ("scale", "offset"):
        for defenses in defense_sets:
            conditions.append(_mk(attack, defenses, backend))
    return conditions


def gazebo_conditions(backend: str = "gazebo") -> list[Condition]:
    """Core matrix plus the ground-plane check (needs a depth map)."""
    base = core_conditions(backend)
    extra = [
        _mk("none", ("ground",), backend),
        _mk("scale", ("ground",), backend),
        _mk("offset", ("ground",), backend),
        _mk("scale", ("nis", "temporal", "ground"), backend),
        _mk("offset", ("nis", "temporal", "ground"), backend),
    ]
    seen = {c.name for c in base}
    return base + [c for c in extra if c.name not in seen]


def stretch_conditions(backend: str = "proxy") -> list[Condition]:
    """Student-t and disagreement detectors on top of the core matrix."""
    extra = [
        _mk("scale", ("student_t",), backend),
        _mk("offset", ("student_t",), backend),
        _mk("scale", ("nis", "student_t"), backend),
        _mk("offset", ("nis", "student_t"), backend),
    ]
    return core_conditions(backend) + extra


def select_conditions(names: list[str], backend: str = "proxy") -> list[Condition]:
    """Filter the core matrix by condition name (for quick dev runs)."""
    wanted = set(names)
    return [c for c in core_conditions(backend) if c.name in wanted]


def navigation_baselines() -> list[Condition]:
    """Return proxy median and oracle comparisons for each depth condition.

    The core no-defense conditions already use the plain Kalman baseline.
    The oracle uses exact proxy ray ranges as a lidar reference.
    """
    return [
        Condition(name=f"{attack if attack != 'none' else 'clean'}__{estimator}",
                  attack=attack, range_estimator=estimator)
        for attack in ("none", "scale", "offset")
        for estimator in ("median", "oracle")
    ]
