"""Check that the offline estimator comparison uses paired samples."""

import importlib
from pathlib import Path

import numpy as np


def test_motion_phases_and_paired_sector_support(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    comparison = importlib.import_module("21_compare_range_estimators")
    assert comparison.motion_phase(.03, .01, .5) == "straight"
    assert comparison.motion_phase(.03, .06, .5) == "turning"
    assert comparison.motion_phase(.001, .001, .5) == "stationary"

    reference = np.array([[1., 2.], [2., 4.]])
    ranges = {"raw": np.array([[2., 9.], [3., 4.]]),
              "kalman": np.array([[1., np.nan], [2., 5.]])}
    results = comparison.score(reference, ranges, np.array(["straight", "turning"]))
    assert results["all"]["sector_samples"] == 3
    assert results["straight"]["raw"]["mae_m"] == 1.
    assert results["turning"]["kalman"]["mae_m"] == .5
    assert results["stationary"]["kalman"] is None
