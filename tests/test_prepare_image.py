"""trellis2_prepare_image: transparency detection, skipping, output path resolution."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from tests.conftest import FakePredictor, alpha_of, make_image
from trellis2_colab_mcp.birefnet import MODELS, analyze_alpha, default_prepared_path
from trellis2_colab_mcp.errors import Trellis2Error


def test_transparent_input_is_passed_through(make_service, predictor, tmp_path: Path) -> None:
    src = make_image(tmp_path / "in" / "cutout.png", transparent=True)
    out = make_service().prepare_image(str(src), None, False)

    assert out["was_already_transparent"] is True
    assert out["engine"] == "passthrough"
    assert predictor.calls == 0
    assert out["prepared_path"] == str(tmp_path / "in" / "cutout_rgba.png")
    assert (out["width"], out["height"]) == (64, 64)
    assert 0.1 < out["foreground_ratio"] < 0.9
    np.testing.assert_array_equal(alpha_of(Path(out["prepared_path"])), alpha_of(src))


def test_opaque_input_runs_background_removal(make_service, predictor, tmp_path: Path) -> None:
    src = make_image(tmp_path / "photo.jpg", transparent=False)
    out = make_service().prepare_image(str(src), None, False)

    assert out["was_already_transparent"] is False
    assert out["engine"] == "birefnet-onnx"
    assert out["model"] == "BiRefNet-lite"
    assert predictor.calls == 1
    prepared = Path(out["prepared_path"])
    assert prepared == tmp_path / "photo_rgba.png"
    assert Image.open(prepared).mode == "RGBA"
    alpha = alpha_of(prepared)
    assert alpha.min() == 0 and alpha.max() == 255
    assert src.exists(), "the original image must never be modified"


def test_force_reprocesses_transparent_input(make_service, predictor, tmp_path: Path) -> None:
    src = make_image(tmp_path / "cutout.png", transparent=True)
    out = make_service().prepare_image(str(src), None, True)
    assert predictor.calls == 1
    assert out["engine"] == "birefnet-onnx"
    assert out["was_already_transparent"] is True


def test_fully_opaque_rgba_counts_as_not_transparent(make_service, predictor, tmp_path: Path) -> None:
    src = make_image(tmp_path / "opaque_rgba.png", transparent=False, mode="RGBA")
    assert analyze_alpha(Image.open(src)).is_transparent is False
    make_service().prepare_image(str(src), None, False)
    assert predictor.calls == 1


def test_explicit_output_path_and_validation(make_service, tmp_path: Path) -> None:
    svc = make_service()
    src = make_image(tmp_path / "a.png", transparent=True)
    target = tmp_path / "nested" / "dir" / "custom.png"
    assert svc.prepare_image(str(src), str(target), False)["prepared_path"] == str(target)
    assert target.is_file()

    with pytest.raises(Trellis2Error) as exc:
        svc.prepare_image(str(src), str(tmp_path / "out.jpg"), False)
    assert exc.value.code == "invalid_output_extension"

    with pytest.raises(Trellis2Error) as exc:
        svc.prepare_image(str(src), str(src), False)
    assert exc.value.code == "invalid_output_path"

    with pytest.raises(Trellis2Error) as exc:
        svc.prepare_image("relative/a.png", None, False)
    assert exc.value.code == "invalid_path"

    with pytest.raises(Trellis2Error) as exc:
        svc.prepare_image(str(tmp_path / "missing.png"), None, False)
    assert exc.value.code == "file_not_found"


def test_tilde_paths_are_expanded(make_service, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    make_image(tmp_path / "pics" / "t.png", transparent=True)
    out = make_service().prepare_image("~/pics/t.png", None, False)
    assert out["prepared_path"] == str((tmp_path / "pics" / "t_rgba.png").resolve())


def test_empty_mask_reports_no_foreground(make_service, tmp_path: Path) -> None:
    svc = make_service(mask_predictor=FakePredictor(empty=True))
    src = make_image(tmp_path / "blank.jpg", transparent=False)
    with pytest.raises(Trellis2Error) as exc:
        svc.prepare_image(str(src), None, False)
    assert exc.value.code == "no_foreground"
    assert "next_action" in exc.value.to_dict()


def test_corrupt_image_is_reported(make_service, tmp_path: Path) -> None:
    bad = tmp_path / "broken.png"
    bad.write_bytes(b"not an image")
    with pytest.raises(Trellis2Error) as exc:
        make_service().prepare_image(str(bad), None, False)
    assert exc.value.code == "unreadable_image"


def test_alpha_analysis_modes(tmp_path: Path) -> None:
    la = Image.new("LA", (10, 10), (128, 0))
    assert analyze_alpha(la).is_transparent
    rgb = Image.new("RGB", (10, 10))
    info = analyze_alpha(rgb)
    assert info.has_alpha_channel is False and info.is_transparent is False
    assert default_prepared_path(Path("/x/y/photo.final.jpg")) == Path("/x/y/photo.final_rgba.png")


def test_birefnet_models_are_mit_and_pinned() -> None:
    for spec in MODELS.values():
        assert spec.license == "MIT"
        assert len(spec.revision) == 40 and len(spec.sha256) == 64
        assert "rmbg" not in spec.repo_id.lower() and "briaai" not in spec.repo_id.lower()
