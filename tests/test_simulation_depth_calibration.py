"""Verify metric inference integration and paired depth report calculations.

The network fixture mimics the official metric model output contract. The NPZ
report test exercises the CLI from an independent working directory.
Arbitrary decisions must go through the `develop` branch first — no ad-hoc
changes directly to `main`/master without a development PR.
"""

import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType

import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_depth_report_uses_aligned_errors_and_panel_mask(tmp_path: Path) -> None:
    """Check signed bias, error spread, and exclusion of invalid pairs."""
    capture_path = tmp_path / "frames.npz"
    report_path = tmp_path / "report.json"
    predictions_path = tmp_path / "predictions.npz"
    preview_dir = tmp_path / "previews"
    np.savez(
        capture_path,
        reference_depth_m=np.array([[[2.0, 4.0], [6.0, 8.0]]]),
        predicted_depth_m=np.array([[[3.0, 3.0], [6.0, np.nan]]]),
        panel_mask=np.array([[[True, False], [False, True]]]),
        rgb=np.zeros((1, 2, 2, 3), dtype=np.uint8),
        timestamp_s=np.array([1.0]),
    )
    completed = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts/03_calibrate_depth.py"),
         "--in", str(capture_path), "--out", str(report_path),
         "--predictions-out", str(predictions_path), "--preview-dir", str(preview_dir)],
        cwd=tmp_path, capture_output=True, text=True, timeout=30,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    report = json.loads(report_path.read_text())
    assert report["overall"]["valid_pixels"] == 3
    assert report["overall"]["bias_m"] == 0.0
    assert report["overall"]["rmse_m"] == pytest.approx(np.sqrt(2 / 3))
    assert report["panel"]["bias_m"] == 1.0
    assert report["background"]["bias_m"] == -0.5
    assert (preview_dir / "frame_0000.png").read_bytes().startswith(b"\x89PNG")
    with np.load(predictions_path, allow_pickle=False) as predictions:
        np.testing.assert_allclose(predictions["predicted_depth_m"], [[[3.0, 3.0], [6.0, np.nan]]])
        np.testing.assert_allclose(predictions["timestamp_s"], [1.0])
        assert predictions["panel_mask"].dtype == np.bool_


def test_metric_depth_loader_restores_original_frame_shape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise local weight loading and patch-aligned prediction on CPU."""
    torch = pytest.importorskip("torch")
    from depth import DepthModel

    class FakeMetricNetwork(torch.nn.Module):
        """Stand in for the upstream metric encoder and decoder contract."""

        def __init__(self, **settings: object) -> None:
            """Store a checkpoint parameter and check indoor model settings."""
            super().__init__()
            self.depth = torch.nn.Parameter(torch.tensor(1.0))
            assert settings["encoder"] == "vits"
            assert settings["max_depth"] == 20.0

        def forward(self, rgb: torch.Tensor) -> torch.Tensor:
            """Return a constant metric map with the upstream batch shape."""
            assert rgb.shape == (1, 3, 28, 42)
            return self.depth.expand(rgb.shape[0], *rgb.shape[-2:])

    metric_package = ModuleType("depth_anything_v2.dpt")
    metric_package.DepthAnythingV2 = FakeMetricNetwork
    monkeypatch.setitem(sys.modules, "depth_anything_v2.dpt", metric_package)
    checkpoint_path = tmp_path / "metric.pth"
    torch.save({"depth": torch.tensor(3.5)}, checkpoint_path)

    model = DepthModel(model_path=checkpoint_path, input_size=28)
    result = model.estimate(np.zeros((20, 30, 3), dtype=np.uint8))
    assert result.shape == (20, 30)
    np.testing.assert_allclose(result, 3.5)


def test_corridor_capture_fixture_matches_proxy_camera_configuration() -> None:
    """Keep camera height, field of view, and resolution in sync with the proxy."""
    from xml.etree import ElementTree

    from common.configuration_loader import load_config

    config = load_config(PROJECT_ROOT)
    world_path = PROJECT_ROOT / "sim/ros2_interface/worlds/corridor.sdf"
    world = ElementTree.parse(world_path)
    rig = world.find(".//model[@name='capture_rig']")
    assert rig is not None
    assert float(rig.findtext("pose").split()[2]) == pytest.approx(config.robot.camera_height_m)
    camera = rig.find(".//sensor[@type='rgbd_camera']/camera")
    assert camera is not None
    assert float(camera.findtext("horizontal_fov")) == pytest.approx(np.deg2rad(config.robot.hfov_deg))
    assert int(camera.findtext("image/width")) == config.robot.camera.width
    assert int(camera.findtext("image/height")) == config.robot.camera.height
    assert world.find(".//model[@name='reference_panel']/link/collision") is None


def test_distance_calibration_recovers_nonnegative_noise_slope() -> None:
    """Recover the known standard deviation in metres from two distance bins."""
    from depth.depth_model_calibrator import summarize_depth_by_distance

    reference_m = np.array([2.0, 2.0, 4.0, 4.0, 8.0])
    predicted_m = reference_m + np.array([-0.3, 0.3, -0.5, 0.5, 0.0])
    report = summarize_depth_by_distance(predicted_m, reference_m, np.array([1.0, 3.0, 5.0, 6.0]))

    assert [row["valid_pixels"] for row in report["bins"]] == [2, 2, 0]
    assert report["range_noise"] == pytest.approx({"a": 0.1, "b": 0.1})


def test_capture_replay_repeats_commands(tmp_path: Path) -> None:
    """Replay a synthetic aligned capture twice and verify identical commands."""
    from common.configuration_loader import load_config

    config = load_config(PROJECT_ROOT)
    camera = config.robot.intrinsics()
    capture = tmp_path / "capture.npz"
    np.savez_compressed(
        capture, timestamp_s=np.array([0.0, 0.1, 0.2]),
        odom_pose=np.array([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.1, 0.0, 0.0]]),
        reference_depth_m=np.full((3, camera.height, camera.width), 4.0, dtype=np.float32),
    )
    first, second = tmp_path / "first.jsonl", tmp_path / "second.jsonl"
    for output in (first, second):
        completed = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "scripts/07_replay_capture.py"),
             "--in", str(capture), "--goal", "2", "0", "--out", str(output)],
            cwd=tmp_path, capture_output=True, text=True, timeout=30,
        )
        assert completed.returncode == 0, completed.stdout + completed.stderr
    assert first.read_bytes() == second.read_bytes()
    trace = [json.loads(line) for line in first.read_text().splitlines()]
    assert len(trace) == 3
    assert all(frame["linear_m_s"] > 0.0 and frame["angular_rad_s"] == 0.0 for frame in trace)
