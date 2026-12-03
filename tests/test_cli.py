"""Tests for the suikire CLI (multi-format, validation, and caching)."""

from pathlib import Path

from typer.testing import CliRunner

import comic_panel.cli as cli_mod
import comic_panel.server as server_mod
from comic_panel.types import PageResult, Panel

runner = CliRunner()


def test_unsupported_extension_rejected():
    result = runner.invoke(cli_mod.app, ["test.pdf"])
    assert result.exit_code == 1
    assert "unsupported" in result.output.lower()


def test_cli_help_shows_formats_and_device_options():
    result = runner.invoke(cli_mod.app, ["--help"])
    assert result.exit_code == 0
    assert ".cbz" in result.output
    assert ".cbr" in result.output
    assert "--device" in result.output
    assert "--model" in result.output


def test_cli_rejects_invalid_device(test_cbz_path: Path):
    result = runner.invoke(
        cli_mod.app, [str(test_cbz_path), "--device", "quantum"]
    )
    assert result.exit_code == 1
    assert "unsupported device" in result.output.lower()


def test_cli_rejects_invalid_conf(test_cbz_path: Path):
    result = runner.invoke(cli_mod.app, [str(test_cbz_path), "--conf", "1.5"])
    assert result.exit_code == 1
    assert "--conf must be between 0.0 and 1.0" in result.output


def test_cli_rejects_missing_archive():
    result = runner.invoke(cli_mod.app, ["does_not_exist.cbz"])
    assert result.exit_code == 1
    assert "archive file not found" in result.output


def test_cli_rejects_missing_model(test_cbz_path: Path, tmp_path: Path):
    missing_model = tmp_path / "missing.onnx"
    result = runner.invoke(
        cli_mod.app,
        [str(test_cbz_path), "--model", str(missing_model)],
    )
    assert result.exit_code == 1
    assert "Model file not found" in result.output


def test_cli_cache_hit_and_rtl_resort_without_redetect(
    test_cbz_path: Path, tmp_path: Path, monkeypatch
):
    fake_model = tmp_path / "fake.onnx"
    fake_model.write_bytes(b"fake-rfdetr-weights")

    left = Panel(x=10, y=10, w=200, h=200, conf=0.9)
    right = Panel(x=250, y=10, w=200, h=200, conf=0.9)
    detect_calls = 0

    def fake_detect(
        images,
        conf=None,
        model_path=None,
        detector="rfdetr",
        device="auto",
        rtl=False,
        on_progress=None,
    ):
        nonlocal detect_calls
        detect_calls += 1
        pages = [
            PageResult(filename=img.name, size=[500, 500], panels=[left, right])
            for img in images
        ]
        if on_progress:
            for idx in range(len(images)):
                on_progress(idx + 1, len(images))
        return pages

    monkeypatch.setattr(cli_mod, "detect_panels", fake_detect)
    monkeypatch.setattr(cli_mod.uvicorn, "run", lambda *a, **kw: None)

    # 1st run (LTR): cache miss -> runs detection
    r1 = runner.invoke(
        cli_mod.app,
        [str(test_cbz_path), "--conf", "0.4", "--model", str(fake_model)],
    )
    assert r1.exit_code == 0
    assert detect_calls == 1
    assert server_mod.pages_data[0].panels == [left, right]

    # 2nd run (RTL, same conf): cache hit -> no detection, panels re-sorted RTL
    r2 = runner.invoke(
        cli_mod.app,
        [str(test_cbz_path), "--conf", "0.4", "--rtl", "--model", str(fake_model)],
    )
    assert r2.exit_code == 0
    assert detect_calls == 1
    assert server_mod.pages_data[0].panels == [right, left]

    # 3rd run (different conf): cache miss -> re-detects
    r3 = runner.invoke(
        cli_mod.app,
        [str(test_cbz_path), "--conf", "0.6", "--model", str(fake_model)],
    )
    assert r3.exit_code == 0
    assert detect_calls == 2
