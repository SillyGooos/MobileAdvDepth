"""Aggregate JSONL results into tables, CSV, LaTeX, and figures."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from common.execution_runtime_helpers import ensure_dir, read_jsonl
from eval.trial_metrics_calculator import aggregate, paired_differences


def load_results(path: str | Path) -> list[dict]:
    return list(read_jsonl(path))


def summarize_file(path: str | Path, level: float = 0.95) -> dict[str, dict]:
    return aggregate(load_results(path), level=level)


def summary_rows(summary: dict[str, dict]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for cond, s in summary.items():
        rows.append({
            "condition": cond,
            "n": s["n"],
            "collision_rate": s["collision"]["rate"],
            "collision_lo": s["collision"]["ci_low"],
            "collision_hi": s["collision"]["ci_high"],
            "safe_stop_rate": s["safe_stop"]["rate"],
            "safe_stop_lo": s["safe_stop"]["ci_low"],
            "safe_stop_hi": s["safe_stop"]["ci_high"],
            "goal_rate": s["goal"]["rate"],
            "goal_lo": s["goal"]["ci_low"],
            "goal_hi": s["goal"]["ci_high"],
            "min_clearance_mean": s["min_clearance"]["mean"],
            "tpr": s["tpr"],
            "fpr": s["fpr"],
            "detection_delay_frames": s["detection_delay_frames"]["mean"],
            "detection_delay_m": s["detection_delay_m"]["mean"],
            "clean_false_alarm": s["clean_false_alarm"]["mean"],
            "latency_total_ms": s["latency_total_ms"],
        })
    return rows


def write_csv(summary: dict[str, dict], path: str | Path) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    rows = summary_rows(summary)
    if not rows:
        path.write_text("", encoding="utf-8")
        return path
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_latex(summary: dict[str, dict], path: str | Path) -> Path:
    """Compact booktabs table (rates as percentages with 95% CI)."""
    path = Path(path)
    ensure_dir(path.parent)

    def pct(x: float) -> str:
        return "--" if x != x else f"{100 * x:.1f}"

    lines = [
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Condition & $n$ & Collision & Safe stop & Goal & TPR & Delay (frames) \\",
        r"\midrule",
    ]
    for cond, s in summary.items():
        c = s["collision"]
        ss = s["safe_stop"]
        g = s["goal"]
        d = s["detection_delay_frames"]["mean"]
        cond_tex = cond.replace("_", "\\_")
        delay_tex = "--" if d != d else f"{d:.1f}"
        lines.append(
            f"{cond_tex} & {s['n']} & "
            f"{pct(c['rate'])} [{pct(c['ci_low'])}, {pct(c['ci_high'])}] & "
            f"{pct(ss['rate'])} & {pct(g['rate'])} & {pct(s['tpr'])} & "
            f"{delay_tex} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def make_figures(records: list[dict], summary: dict[str, dict],
                 out_dir: str | Path, level: float = 0.95) -> list[Path]:
    """Write rate/delay/latency figures; returns the paths created."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    out_dir = ensure_dir(out_dir)
    conds = list(summary.keys())
    paths: list[Path] = []

    # 1. outcome rates with CI
    fig, ax = plt.subplots(figsize=(max(8, 0.7 * len(conds)), 4.5))
    x = np.arange(len(conds))
    width = 0.27
    for k, (key, label, color) in enumerate([
        ("collision", "Collision", "#c0392b"),
        ("safe_stop", "Safe stop", "#e67e22"),
        ("goal", "Goal", "#27ae60"),
    ]):
        s = summary
        vals = [100 * s[c][key]["rate"] for c in conds]
        lo = [100 * (s[c][key]["rate"] - s[c][key]["ci_low"]) for c in conds]
        hi = [100 * (s[c][key]["ci_high"] - s[c][key]["rate"]) for c in conds]
        ax.bar(x + (k - 1) * width, vals, width, label=label, color=color,
               yerr=[lo, hi], capsize=2, error_kw={"lw": 0.8})
    ax.set_xticks(x)
    ax.set_xticklabels(conds, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("rate (%)")
    ax.set_title("Navigation outcomes with Wilson 95% CI")
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    p = out_dir / "outcomes.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    paths.append(p)

    # 2. detection delay
    attack_conds = [c for c in conds if summary[c]["tpr"] == summary[c]["tpr"]]
    if attack_conds:
        fig, ax = plt.subplots(figsize=(max(6, 0.6 * len(attack_conds)), 4))
        vals = [summary[c]["detection_delay_frames"]["mean"] for c in attack_conds]
        ax.bar(range(len(attack_conds)), vals, color="#2980b9")
        ax.set_xticks(range(len(attack_conds)))
        ax.set_xticklabels(attack_conds, rotation=45, ha="right", fontsize=7)
        ax.set_ylabel("frames after first attacked frame")
        ax.set_title("Detection delay (mean)")
        fig.tight_layout()
        p = out_dir / "detection_delay.png"
        fig.savefig(p, dpi=160)
        plt.close(fig)
        paths.append(p)

    # 3. latency breakdown
    fig, ax = plt.subplots(figsize=(max(8, 0.7 * len(conds)), 4))
    keys = sorted({k for c in conds for k in summary[c].get("latency_ms", {})})
    bottom = np.zeros(len(conds))
    for k in keys:
        vals = np.array([summary[c].get("latency_ms", {}).get(k, 0.0) for c in conds])
        ax.bar(range(len(conds)), vals, bottom=bottom, label=k)
        bottom += vals
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels(conds, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("ms / step")
    ax.set_title("Per-step latency breakdown")
    ax.legend(fontsize=8)
    fig.tight_layout()
    p = out_dir / "latency.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    paths.append(p)
    return paths


def paired_table(records: list[dict],
                 pairs: list[tuple[str, str, str]]) -> list[dict]:
    """Run McNemar for ``(cond_a, cond_b, metric)`` triples."""
    out = []
    for a, b, metric in pairs:
        res = paired_differences(records, a, b, metric=metric)
        out.append({"baseline": a, "comparison": b, "metric": metric, **res})
    return out


def write_proxy_paired_comparisons(records: list[dict], path: str | Path) -> Path:
    """Write exact paired tests against the no-defense baseline in each family."""
    condition_names = {record["condition"] for record in records}
    pairs = []
    for family in ("clean", "scale", "offset"):
        baseline = family if family == "clean" else f"{family}__none"
        if baseline not in condition_names:
            continue
        for comparison in sorted(condition_names):
            if comparison == baseline or not comparison.startswith(f"{family}__"):
                continue
            for metric in ("goal", "collision", "safe_stop"):
                pairs.append((baseline, comparison, metric))

    output_path = Path(path)
    ensure_dir(output_path.parent)
    with output_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=[
            "baseline", "comparison", "metric", "n", "baseline_only", "comparison_only", "p_value",
        ])
        writer.writeheader()
        for row in paired_table(records, pairs):
            row["baseline_only"] = row.pop("b")
            row["comparison_only"] = row.pop("c")
            writer.writerow(row)
    return output_path
