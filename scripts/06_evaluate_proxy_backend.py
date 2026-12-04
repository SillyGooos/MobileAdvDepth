#!/usr/bin/env python3
"""06 — fast paired evaluation on the 2-D proxy backend.

Examples
--------
Quick smoke (5 seeds, all core conditions, resume-safe)::

    python scripts/06_evaluate_proxy_backend.py --limit 5 --out data/results/smoke.jsonl

Full core matrix (100 seeds)::

    python scripts/06_evaluate_proxy_backend.py --out data/results/core_proxy.jsonl

Selected conditions only::

    python scripts/06_evaluate_proxy_backend.py --conditions scale__none scale__nis \
        --limit 10 --step-logs
"""

from __future__ import annotations

from pathlib import Path

from shared_cli_helpers import base_parser, load

from eval.experiment_conditions import core_conditions, navigation_baselines
from eval.paired_trial_runner import default_seeds, run_experiment
from sim.two_d_corridor_proxy_backend import ProxyBackend


def main() -> int:
    p = base_parser("Paired evaluation on the 2-D proxy backend")
    p.add_argument("--conditions", nargs="*", default=None,
                   help="condition names (default: all core conditions); select clean__median or clean__oracle for navigation baselines")
    p.add_argument("--n-trials", type=int, default=None,
                   help="number of seeds (default: eval.n_trials)")
    p.add_argument("--tag", default="core_proxy", help="output filename tag")
    p.add_argument("--step-logs", action="store_true",
                   help="write per-step JSONL for timelines")
    args = p.parse_args()

    cfg = load(args)
    conditions = core_conditions("proxy")
    if args.conditions:
        wanted = set(args.conditions)
        available_conditions = conditions + navigation_baselines()
        unknown_names = wanted - {condition.name for condition in available_conditions}
        if unknown_names:
            p.error(f"unknown conditions: {', '.join(sorted(unknown_names))}")
        conditions = [condition for condition in available_conditions if condition.name in wanted]

    seeds = default_seeds(cfg, args.n_trials)
    if args.limit:
        seeds = seeds[: args.limit]

    out = Path(args.out) if args.out else (
        cfg.path(cfg.eval.output_dir) / f"{args.tag}.jsonl"
    )
    step_dir = out.parent / f"{out.stem}_steps" if args.step_logs else None

    run_experiment(
        cfg, conditions, seeds,
        backend_factory=lambda cond: ProxyBackend(cfg),
        out_path=out,
        resume=not args.no_resume,
        level=cfg.eval.wilson_ci_level,
        step_log_dir=step_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
