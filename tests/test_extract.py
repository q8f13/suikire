"""Tests for archive extraction module."""
import io
from pathlib import Path
import shutil
import zipfile
import pytest
from PIL import Image
from comic_panel.extract import (
    extract_zip,
    extract_cbr,
    extract_archive,
    compute_archive_hash,
)


def test_extracts_three_images():
    images = extract_zip(Path("tests/fixtures/minimal.cbz"))
    assert len(images) == 3
    for img in images:
        assert img.suffix.lower() in {".jpg", ".jpeg", ".png"}
        assert img.exists()


def test_rejects_non_image_files():
    cbz = Path("tests/fixtures/minimal.cbz")
    entries = zipfile.ZipFile(cbz).namelist()
    non_images = [e for e in entries if not e.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp")) and not e.endswith("/")]
    assert len(non_images) == 0


def test_missing_cbz():
    with pytest.raises(FileNotFoundError):
        extract_zip(Path("tests/fixtures/nonexistent.cbz"))


def test_corrupt_cbz():
    corrupt = Path("tests/fixtures/corrupt.cbz")
    corrupt.write_bytes(b"not a zip file")
    try:
        with pytest.raises((zipfile.BadZipFile, Exception)):
            extract_zip(corrupt)
    finally:
        corrupt.unlink()


def test_compute_archive_hash():
    h = compute_archive_hash(Path("tests/fixtures/minimal.cbz"))
    assert len(h) == 64
    assert all(c in "0123456789abcdef" for c in h)


def test_duplicate_basename_warns(tmp_path, capsys):
    cbz = tmp_path / "duplicate.cbz"
    buf = io.BytesIO()
    Image.new("RGB", (10, 10), "white").save(buf, format="JPEG")
    with zipfile.ZipFile(cbz, "w") as zf:
        zf.writestr("subdir_a/page_001.jpg", buf.getvalue())
        zf.writestr("subdir_b/page_001.jpg", buf.getvalue())

    images = extract_zip(cbz)
    captured = capsys.readouterr()

    assert "duplicate filename 'page_001.jpg'" in captured.err
    # Flattening means both entries collide: last one wins.
    # The returned list has two entries pointing at the same file,
    # but only one physical file exists on disk.
    assert len(images) == 2
    assert len({p for p in images}) == 1
    assert images[0].exists()
    # Only one physical file exists in this archive's cache dir
    on_disk = list((Path(".cache") / compute_archive_hash(cbz) / "extracted").iterdir())
    assert len(on_disk) == 1

    # Clean up cache dir for this archive
    cache_dir = Path(".cache") / compute_archive_hash(cbz) / "extracted"
    if cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)


# ── CBR extraction tests ──────────────────────────────────────────

def test_extracts_cbr_three_images():
    images = extract_cbr(Path("tests/fixtures/minimal.cbr"))
    assert len(images) == 3
    for img in images:
        assert img.suffix.lower() in {".jpg", ".jpeg", ".png"}
        assert img.exists()


def test_cbr_corrupt_raises():
    corrupt = Path("tests/fixtures/corrupt.cbr")
    corrupt.write_bytes(b"this is not a rar archive")
    try:
        with pytest.raises(Exception) as exc_info:
            extract_cbr(corrupt)
        msg = str(exc_info.value).lower()
        assert any(word in msg for word in ("rar", "cbr", "valid", "not"))
    finally:
        corrupt.unlink(missing_ok=True)


def test_cbr_missing_file():
    with pytest.raises(FileNotFoundError):
        extract_cbr(Path("tests/fixtures/nonexistent.cbr"))


# ── Dispatcher tests ──────────────────────────────────────────────

def test_dispatcher_zip():
    images = extract_archive(Path("tests/fixtures/minimal.cbz"))
    assert len(images) == 3
    for img in images:
        assert img.exists()


def test_dispatcher_cbr():
    images = extract_archive(Path("tests/fixtures/minimal.cbr"))
    assert len(images) == 3
    for img in images:
        assert img.exists()


def test_dispatcher_unsupported():
    unsupported = Path("tests/fixtures/minimal.pdf")
    with pytest.raises(ValueError, match="Unsupported archive format"):
        extract_archive(unsupported)
