"""Verify the replay isolates measurement rejection and uses recorded motion."""

import importlib
from pathlib import Path

from common.configuration_loader import GAZEBO_CAMERA_OVERRIDES, load_config

ROOT = Path(__file__).resolve().parents[1]


def test_replay_uses_exact_motion_and_exposes_rejection_feedback(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    replay = importlib.import_module("18_replay_nis").replay
    config = load_config(ROOT, GAZEBO_CAMERA_OVERRIDES)
    source = "reference_masked_m"
    trace = [
        {
            "timestamp_s": index,
            "world_xy": [0.0, 0.0],
            "prediction_motion": {
                "travel_m": 0.25 if 3 <= index < 8 else 0.0,
                "yaw_delta_rad": 0.0,
            },
            "matched_depth": {source: [4.0] * config.robot.sector_count},
        }
        for index in range(40)
    ]
    production = replay(trace, config, source)
    accepted = replay(trace, config, source, exclude_flags=False)
    no_translation = replay(trace, config, source, translate=False)

    assert production["motion_source"] == "wheel_odometry"
    assert production["first_flag_frame"] == accepted["first_flag_frame"]
    assert production["flagged_frames"] > accepted["flagged_frames"] > 0
    assert production["stop_frames"] > accepted["stop_frames"]
    assert no_translation["flagged_frames"] == 0
