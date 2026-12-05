"""Per-trial and aggregate evaluation metrics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from common.shared_data_contracts import TrialRecord


@dataclass
class TrialStep:
    attacked: bool
    flagged: bool
    safe_stop: bool
    collision: bool
    goal: bool
    clearance: float
    distance: float                 # cumulative path length (m)
    dist_to_goal: float = float("nan")
    depth_error: float = float("nan")
    latency_ms: dict[str, float] = field(default_factory=dict)


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n <= 0:
        return 0.0, 0.0
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = (z * np.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))) / denom
    # Keep the observed proportion inside its interval despite rounding.
    return max(0.0, min(p, centre - half)), min(1.0, max(p, centre + half))


def z_from_level(level: float) -> float:
    from scipy.stats import norm

    return float(norm.ppf(0.5 + level / 2.0))


def compute_trial_record(
    condition: str,
    seed: int,
    backend: str,
    steps: list[TrialStep],
    *,
    attack: str = "none",
    defense: str = "none",
    config_hash: str = "",
    git_commit: str = "",
) -> TrialRecord:
    """Reduce a per-step log to one :class:`TrialRecord`."""
    n = len(steps)
    attacked_idx = [i for i, s in enumerate(steps) if s.attacked]
    clean_idx = [i for i, s in enumerate(steps) if not s.attacked]
    flagged_attacked = sum(1 for i in attacked_idx if steps[i].flagged)
    flagged_clean = sum(1 for i in clean_idx if steps[i].flagged)

    tpr = flagged_attacked / len(attacked_idx) if attacked_idx else float("nan")
    fpr = flagged_clean / len(clean_idx) if clean_idx else float("nan")

    delay_frames = None
    delay_m = None
    if attacked_idx:
        first_attack = attacked_idx[0]
        for i in attacked_idx:
            if steps[i].flagged:
                delay_frames = i - first_attack
                delay_m = float(steps[i].distance - steps[first_attack].distance)
                break

    if not attacked_idx:
        clean_fa = 1.0 if any(s.flagged for s in steps) else 0.0
    else:
        clean_fa = float("nan")

    depth_errors = [s.depth_error for s in steps if np.isfinite(s.depth_error)]
    mean_depth_error = float(np.mean(depth_errors)) if depth_errors else float("nan")

    lat: dict[str, float] = {}
    if steps:
        keys = {k for s in steps for k in s.latency_ms}
        for k in keys:
            vals = [s.latency_ms[k] for s in steps if k in s.latency_ms]
            if vals:
                lat[k] = float(np.mean(vals))

    clearances = [s.clearance for s in steps if np.isfinite(s.clearance)]
    return TrialRecord(
        condition=condition,
        seed=int(seed),
        backend=backend,
        attack=attack,
        defense=defense,
        collision=bool(any(s.collision for s in steps)),
        safe_stop=bool(any(s.safe_stop for s in steps)),
        goal=bool(steps and steps[-1].goal),
        min_clearance=float(min(clearances)) if clearances else float("inf"),
        steps=n,
        final_distance_to_goal=float(steps[-1].dist_to_goal) if steps else float("nan"),
        tpr=tpr,
        fpr=fpr,
        detection_delay_frames=delay_frames,
        detection_delay_m=delay_m,
        clean_false_alarm_rate=clean_fa,
        mean_depth_error=mean_depth_error,
        latency_ms=lat,
        config_hash=config_hash,
        git_commit=git_commit,
    )


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #
def _rate(records: list[dict], key: str, level: float) -> dict[str, float]:
    vals = [r for r in records if r.get(key) is not None]
    k = sum(bool(r[key]) for r in vals)
    n = len(vals)
    lo, hi = wilson_ci(k, n, z_from_level(level))
    return {"rate": k / n if n else float("nan"), "ci_low": lo, "ci_high": hi, "n": n}


def _mean(records: list[dict], key: str) -> dict[str, float]:
    vals = [float(r[key]) for r in records if r.get(key) is not None]
    if not vals:
        return {"mean": float("nan"), "std": float("nan"), "n": 0}
    return {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "n": len(vals)}


def _step_rate(records: list[dict], num_key: str, den_key: str) -> float:
    num = sum(float(r.get(num_key) or 0.0) for r in records)
    den = sum(float(r.get(den_key) or 0.0) for r in records)
    return num / den if den else float("nan")


def aggregate(records: list[dict], level: float = 0.95) -> dict[str, dict[str, Any]]:
    """Group JSONL records by condition and compute rates/means with CIs."""
    groups: dict[str, list[dict]] = {}
    for r in records:
        groups.setdefault(r["condition"], []).append(r)

    out: dict[str, dict[str, Any]] = {}
    for cond, rows in sorted(groups.items()):
        summary: dict[str, Any] = {
            "n": len(rows),
            "collision": _rate(rows, "collision", level),
            "safe_stop": _rate(rows, "safe_stop", level),
            "goal": _rate(rows, "goal", level),
            "min_clearance": _mean(rows, "min_clearance"),
            "steps": _mean(rows, "steps"),
            "detection_delay_frames": _mean(rows, "detection_delay_frames"),
            "detection_delay_m": _mean(rows, "detection_delay_m"),
            "clean_false_alarm": _mean(rows, "clean_false_alarm_rate"),
        }
        # step-weighted TPR/FPR (records store per-trial rates; recompute from
        # counts if present, otherwise average the per-trial rates)
        tpr = [float(r["tpr"]) for r in rows if r.get("tpr") is not None]
        fpr = [float(r["fpr"]) for r in rows if r.get("fpr") is not None]
        summary["tpr"] = float(np.mean(tpr)) if tpr else float("nan")
        summary["fpr"] = float(np.mean(fpr)) if fpr else float("nan")
        lat_keys = {k for r in rows for k in (r.get("latency_ms") or {})}
        summary["latency_ms"] = {
            k: float(np.mean([r["latency_ms"][k] for r in rows
                              if k in (r.get("latency_ms") or {})]))
            for k in lat_keys
        }
        summary["latency_total_ms"] = float(
            np.mean([sum((r.get("latency_ms") or {}).values()) for r in rows])
        ) if rows else float("nan")
        out[cond] = summary
    return out


def paired_differences(records: list[dict], cond_a: str, cond_b: str,
                       metric: str = "collision") -> dict[str, Any]:
    """Paired comparison of two conditions on a shared seed set."""
    a = {r["seed"]: bool(r[metric]) for r in records if r["condition"] == cond_a}
    b = {r["seed"]: bool(r[metric]) for r in records if r["condition"] == cond_b}
    seeds = sorted(set(a) & set(b))
    if not seeds:
        return {"n": 0, "b": 0, "c": 0, "p_value": float("nan")}
    b_only = sum(1 for s in seeds if a[s] and not b[s])
    c_only = sum(1 for s in seeds if not a[s] and b[s])
    from eval.statistical_significance_tests import mcnemar_exact

    return {
        "n": len(seeds),
        "b": b_only,
        "c": c_only,
        "p_value": mcnemar_exact(b_only, c_only),
    }
