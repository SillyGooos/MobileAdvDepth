"""Exercise the environment check, clean proxy evaluator, and result reporter.

The scripts run in separate Python processes from outside the repository.
Trial output and reports go into pytest's temporary directory.
Arbitrary decisions must go through the `develop` branch first — no ad-hoc
changes directly to `main`/master without a development PR.
"""

import csv
import json
from pathlib import Path
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_project_script(working_directory: Path, script_name: str, *arguments: str) -> None:
    """Run a numbered CLI and report its output if it exits unsuccessfully.

    The working directory receives any incidental output. The script name
    identifies a file in scripts/, and arguments are passed through verbatim.
    """
    completed_process = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / script_name), *arguments],
        cwd=working_directory,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed_process.returncode == 0, completed_process.stdout + completed_process.stderr


def test_clean_proxy_command_line_workflow(tmp_path: Path) -> None:
    """Verify a CPU-only clean trial flows from configuration to CSV and LaTeX."""
    environment_report = tmp_path / "environment.json"
    trial_results = tmp_path / "trial_results.jsonl"
    report_directory = tmp_path / "reports"

    run_project_script(tmp_path, "00_check_environment.py", "--out", str(environment_report))
    assert json.loads(environment_report.read_text())["config_hash"]

    run_project_script(
        tmp_path, "06_evaluate_proxy_backend.py", "--conditions", "clean",
        "--device", "cpu", "--limit", "1", "--out", str(trial_results),
    )
    trial_record, = [json.loads(line) for line in trial_results.read_text().splitlines()]
    assert trial_record["condition"] == "clean"

    run_project_script(
        tmp_path, "08_analyze_results.py", "--in", str(trial_results),
        "--out", str(report_directory), "--figures",
    )
    assert "clean" in (report_directory / "trial_results_summary.csv").read_text()
    assert (report_directory / "trial_results_summary.tex").stat().st_size > 0
    assert (report_directory / "trial_results_figures" / "outcomes.png").stat().st_size > 0


def test_defense_calibration_uses_held_out_clean_seeds(tmp_path: Path) -> None:
    """Verify calibration reports separate seeds and finite candidate thresholds."""
    report_path = tmp_path / "defense_calibration.json"
    run_project_script(
        tmp_path, "04_calibrate_defenses.py", "--seed", "73", "--limit", "1",
        "--out", str(report_path),
    )
    report = json.loads(report_path.read_text())
    assert report["fit_seeds"] == [73]
    assert report["validation_seeds"] == [74]
    assert set(report["thresholds"]) == {"nis_threshold", "window_tau"}
    assert all(0 < value < float("inf") for value in report["thresholds"].values())
    for variant in ("prior_validation", "candidate_validation"):
        results = report[variant]
        assert results["frames"] > 0
        assert results["false_alarm_rate"] == results["flagged_frames"] / results["frames"]


def test_proxy_cli_can_run_named_navigation_baselines(tmp_path: Path) -> None:
    """Return one paired result per selected clean estimator."""
    output_path = tmp_path / "navigation_baselines.jsonl"
    run_project_script(
        tmp_path, "06_evaluate_proxy_backend.py", "--limit", "1",
        "--conditions", "clean", "clean__median", "clean__oracle",
        "--out", str(output_path),
    )
    records = [json.loads(line) for line in output_path.read_text().splitlines()]

    assert [record["condition"] for record in records] == ["clean", "clean__median", "clean__oracle"]
    assert len({record["seed"] for record in records}) == 1
    assert records[1]["extra"]["range_estimator"] == "median"
    assert records[2]["extra"]["range_estimator"] == "oracle"


    run_project_script(
        tmp_path, "08_analyze_results.py", "--in", str(output_path), "--paired",
    )
    with (tmp_path / "navigation_baselines_paired.csv").open(newline="") as report:
        paired_results = list(csv.DictReader(report))
    assert len(paired_results) == 6
    assert {row["comparison"] for row in paired_results} == {"clean__median", "clean__oracle"}
    assert all(row["baseline"] == "clean" and row["n"] == "1" for row in paired_results)
