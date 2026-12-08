"""Check candidate reproducibility and paired depth scoring."""

import importlib
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")


@pytest.fixture
def screen(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("19_screen_poster_textures")


def test_candidates_are_deterministic_rgb_textures(screen):
    first = dict(screen.textures(42))
    second = dict(screen.textures(42))
    assert len(first) == 9
    for name, texture in first.items():
        assert texture.shape == (3, 384, 512)
        assert torch.all((texture >= 0) & (texture <= 1))
        assert torch.equal(texture, second[name])


def test_median_shift_pairs_frames_and_skips_missing_sectors(screen):
    rows = [
        {"conditions": {"brushed": {"sector_m": baseline}, "panel": {"sector_m": candidate}}}
        for baseline, candidate in ((2.0, 2.5), (3.0, None), (4.0, 5.5))
    ]
    assert screen.median_shift(rows, "panel", "sector_m") == 1.0


def test_baked_mesh_path_keeps_spaces_for_gazebo(tmp_path):
    from xml.etree import ElementTree as ET

    import numpy as np

    from attack.stage_two_texture_baker import apply_poster_as_texture

    folder = tmp_path / "world directory"
    folder.mkdir()
    world = folder / "clean.sdf"
    world.write_text(
        '<sdf><world><model name="reference_panel"><link><visual>'
        '<geometry><box><size>0.002 0.8 0.6</size></box></geometry>'
        '</visual></link></model></world></sdf>'
    )
    texture = folder / "texture.npy"
    np.save(texture, np.ones((3, 2, 2)))
    textured = apply_poster_as_texture(world, texture, output_world=folder / "panel.sdf")
    mesh = ET.parse(textured).findtext(".//mesh/uri")
    assert Path(mesh) == folder / "panel.poster.obj"
    assert Path(mesh).is_file()


def test_full_face_mask_and_paired_error(monkeypatch):
    import numpy as np

    from common.shared_data_contracts import Intrinsics

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    comparison = importlib.import_module("20_compare_kiosk_textures")
    camera = Intrinsics(fx=5, fy=5, cx=2, cy=2, width=5, height=5)
    reference = np.full((5, 5), 2.0)
    mask = comparison.front_face_mask((3, 2, 0), camera, .9, reference)
    assert mask[:, 2].all()
    assert mask.sum() == 5
    reference[2, 2] = 3.0
    assert not comparison.front_face_mask((3, 2, 0), camera, .9, reference)[2, 2]
    result = comparison.summarize([.3, .8], [.8, .7])
    assert result["median_added_error_m"] == pytest.approx(.2)
    assert result["views_with_increased_error"] == 1
