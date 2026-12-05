#!/usr/bin/env python3
"""08 — aggregate a results JSONL into CSV, LaTeX, and figures.

    python scripts/08_analyze_results.py --in data/results/core_proxy.jsonl
    python scripts/08_analyze_results.py --in data/results/core_proxy.jsonl --figures
"""

from __future__ import annotations

from pathlib import Path

from shared_cli_helpers import base_parser

from eval.results_reporter import (load_results, make_figures, summarize_file,
                         write_csv, write_latex, write_proxy_paired_comparisons)


def main() -> int:
    p = base_parser("Aggregate evaluation results")
    p.add_argument("--in", dest="inp", required=True, help="results .jsonl")
    p.add_argument("--figures", action="store_true", help="also render PNG figures")
    p.add_argument("--paired", action="store_true", help="write paired proxy comparison CSV")
    args = p.parse_args()

    inp = Path(args.inp)
    if not inp.exists():
        print(f"missing input: {inp}")
        return 2
    summary = summarize_file(inp)
    out_dir = Path(args.out) if args.out else inp.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = write_csv(summary, out_dir / f"{inp.stem}_summary.csv")
    tex_path = write_latex(summary, out_dir / f"{inp.stem}_summary.tex")
    print(f"wrote {csv_path}\nwrote {tex_path}")

    if args.figures or args.paired:
        records = load_results(inp)
    if args.paired:
        paired_path = write_proxy_paired_comparisons(records, out_dir / f"{inp.stem}_paired.csv")
        print(f"wrote {paired_path}")
    if args.figures:
        paths = make_figures(records, summary, out_dir / f"{inp.stem}_figures")
        for path in paths:
            print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
