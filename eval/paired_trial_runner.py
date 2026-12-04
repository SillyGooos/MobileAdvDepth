"""Resumable paired-trial runner.

Every trial is a pure function of ``(condition, seed)``.  Results are appended
to JSONL and flushed after each trial, so a Kaggle session that dies halfway
can be resumed by re-running the same command.  A summary JSON snapshot is
written every ``eval.checkpoint_every`` trials.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from common.configuration_loader import ProjectConfig, config_hash
from common.execution_runtime_helpers import (RunContext, append_jsonl, ensure_dir, read_jsonl,
                            write_json, write_jsonl)
from common.shared_data_contracts import Condition, Pose, TrialRecord
from eval.trial_metrics_calculator import TrialStep, aggregate, compute_trial_record
from nav.perception_defense_planning_pipeline import Pipeline

BackendFactory = Callable[[Condition], object]


def default_seeds(cfg: ProjectConfig, n: int | None = None) -> list[int]:
    n = cfg.eval.n_trials if n is None else int(n)
    return [int(cfg.eval.seed) + i for i in range(n)]


def _backend_odom(backend) -> Pose:
    pose = getattr(backend, "odom", None)
    if pose is None:
        pose = getattr(backend, "pose")
    return pose


def run_episode(cfg: ProjectConfig, condition: Condition, seed: int,
                backend, *, step_log_path: str | Path | None = None,
                verbose: bool = False,
                observe_scores: Callable[[dict[str, np.ndarray]], None] | None = None,
                ) -> tuple[TrialRecord, list[TrialStep]]:
    """Run an episode and return its record and per-step metrics.

    An optional observer receives each frame of defense scores before the
    backend advances. The observer can collect scores for calibration.
    """
    backend.reset(condition, seed)
    # The backend confirms arrival from ground truth. Keep steering from
    # odometry even if drift makes the estimated pose enter the goal early.
    pipeline = Pipeline(
        cfg, condition.defenses, stop_at_estimated_goal=False,
        range_estimator=condition.range_estimator,
    )

    steps: list[TrialStep] = []
    step_rows: list[dict] = []
    cumulative = 0.0

    t0 = time.perf_counter()
    obs = backend.observe()
    observe_ms = (time.perf_counter() - t0) * 1e3

    goal = tuple(getattr(backend, "goal", (np.inf, np.inf)))
    max_steps = int(cfg.eval.max_steps)

    for t in range(max_steps):
        pose = _backend_odom(backend)
        u = float(getattr(backend, "last_u", 0.0))
        yaw_delta = float(getattr(backend, "last_yaw_delta", 0.0))
        depth = getattr(backend, "last_depth", None)

        t0 = time.perf_counter()
        out = pipeline.step(obs, pose, goal, u, yaw_delta, depth=depth)
        pipeline_ms = (time.perf_counter() - t0) * 1e3
        if observe_scores is not None:
            observe_scores(out.scores)

        t0 = time.perf_counter()
        info = backend.step(out.command)
        backend_ms = (time.perf_counter() - t0) * 1e3

        cumulative += abs(u)
        dist_to_goal = float(np.hypot(goal[0] - info.pose.x,
                                      goal[1] - info.pose.y))
        flagged = bool(np.any(out.defense.flags))
        steps.append(TrialStep(
            attacked=bool(info.attacked),
            flagged=flagged,
            safe_stop=bool(out.safe_stop),
            collision=bool(info.collision),
            goal=bool(info.goal),
            clearance=float(info.min_clearance),
            distance=cumulative,
            dist_to_goal=dist_to_goal,
            latency_ms={"observe": observe_ms, "pipeline": pipeline_ms,
                        "backend_step": backend_ms},
        ))
        if step_log_path is not None:
            step_rows.append({
                "t": t,
                "attacked": bool(info.attacked),
                "flagged": flagged,
                "safe_stop": bool(out.safe_stop),
                "collision": bool(info.collision),
                "goal": bool(info.goal),
                "clearance": float(info.min_clearance),
                "distance": cumulative,
                "dist_to_goal": dist_to_goal,
                "v": float(out.command.v),
                "w": float(out.command.w),
                "reason": out.command.reason,
                "n_flagged": int(np.sum(out.defense.flags)),
            })

        if verbose:
            print(f"  t={t:3d} atk={int(info.attacked)} flg={int(flagged)} "
                  f"v={out.command.v:.2f} clr={info.min_clearance:+.2f} "
                  f"goal={int(info.goal)} coll={int(info.collision)}")

        if info.done:
            break
        t0 = time.perf_counter()
        obs = backend.observe()
        observe_ms = (time.perf_counter() - t0) * 1e3

    if step_log_path is not None:
        write_jsonl(step_log_path, step_rows)

    record = compute_trial_record(
        condition=condition.name,
        seed=seed,
        backend=condition.backend,
        steps=steps,
        attack=condition.attack,
        defense=condition.defense,
        config_hash=config_hash(cfg),
    )
    if condition.range_estimator != "kalman":
        record.extra["range_estimator"] = condition.range_estimator
    return record, steps


def run_experiment(
    cfg: ProjectConfig,
    conditions: Iterable[Condition],
    seeds: Iterable[int],
    backend_factory: BackendFactory,
    out_path: str | Path,
    *,
    resume: bool = True,
    level: float = 0.95,
    step_log_dir: str | Path | None = None,
    verbose: bool = False,
    limit: int | None = None,
) -> dict:
    """Run the paired matrix, resuming from ``out_path`` if present."""
    conditions = list(conditions)
    seeds = list(seeds)
    if limit is not None:
        seeds = seeds[: int(limit)]

    out_path = Path(out_path)
    ensure_dir(out_path.parent)
    ctx = RunContext.create(cfg.root, out_path.parent,
                            config_hash=config_hash(cfg), seed=cfg.eval.seed,
                            device="auto")
    meta_path = out_path.with_suffix(".meta.json")
    write_json(meta_path, {
        **ctx.provenance(),
        "conditions": [c.name for c in conditions],
        "seeds": seeds,
        "n_conditions": len(conditions),
        "n_seeds": len(seeds),
        "max_steps": cfg.eval.max_steps,
    })

    done: set[tuple[str, int]] = set()
    if resume and out_path.exists():
        for row in read_jsonl(out_path):
            done.add((row.get("condition"), int(row.get("seed", -1))))
        if done:
            print(f"resume: {len(done)} trials already in {out_path}")

    if step_log_dir is not None:
        step_log_dir = ensure_dir(step_log_dir)

    total = len(conditions) * len(seeds)
    ran = 0
    t_start = time.time()
    for seed in seeds:
        for cond in conditions:
            if (cond.name, int(seed)) in done:
                continue
            backend = backend_factory(cond)
            try:
                log_path = None
                if step_log_dir is not None:
                    log_path = Path(step_log_dir) / f"{cond.name}__seed{seed}.jsonl"
                record, _ = run_episode(
                    cfg, cond, int(seed), backend,
                    step_log_path=log_path, verbose=verbose,
                )
            finally:
                try:
                    backend.close()
                except Exception:
                    pass

            append_jsonl(out_path, record.to_dict(), flush=True)
            ran += 1
            elapsed = time.time() - t_start
            rate = ran / elapsed if elapsed > 0 else 0.0
            print(f"[{ran:4d}/{total - len(done)}] {cond.name:32s} "
                  f"seed={seed:<4d} coll={int(record.collision)} "
                  f"goal={int(record.goal)} stop={int(record.safe_stop)} "
                  f"({rate:.2f} trials/s)")

            if cfg.eval.checkpoint_every > 0 and ran % cfg.eval.checkpoint_every == 0:
                rows = list(read_jsonl(out_path))
                summary = aggregate(rows, level=level)
                write_json(out_path.with_suffix(".summary.json"), summary)

    rows = list(read_jsonl(out_path))
    summary = aggregate(rows, level=level)
    write_json(out_path.with_suffix(".summary.json"), summary)
    print(f"wrote {len(rows)} records -> {out_path}")
    return summary
