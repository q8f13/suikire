"""Tests for the suikire CLI (multi-format support)."""

import subprocess


def test_unsupported_extension_rejected():
    result = subprocess.run(
        ["uv", "run", "suikire", "test.pdf"],
        capture_output=True, text=True, encoding="utf-8"
    )
    assert result.returncode != 0
    assert "unsupported" in result.stderr.lower() or "supported" in result.stderr.lower()


def test_cli_help_shows_formats():
    result = subprocess.run(
        ["uv", "run", "suikire", "--help"],
        capture_output=True, text=True, encoding="utf-8"
    )
    assert result.returncode == 0
    assert ".cbz" in result.stdout
    assert ".cbr" in result.stdout
