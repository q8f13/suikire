"""Tests for archive extraction module (ZIP/CBZ and RAR/CBR)."""

import io
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from comic_panel.extract import (
    compute_archive_hash,
    extract_archive,
    extract_cbr,
    extract_zip,
)


def _make_png_bytes(
    width: int = 20, height: int = 30, color: tuple[int, int, int] = (255, 0, 0)
) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def test_extracts_three_images(test_cbz_path: Path):
    images = extract_zip(test_cbz_path)
    assert len(images) == 3
    for img in images:
        assert img.suffix.lower() in {".jpg", ".jpeg", ".png"}
        assert img.exists()


def test_rejects_non_image_files(test_cbz_path: Path):
    with zipfile.ZipFile(test_cbz_path) as zf:
        entries = zf.namelist()
    non_images = [
        e
        for e in entries
        if not e.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"))
        and not e.endswith("/")
    ]
    assert len(non_images) == 0


def test_missing_cbz():
    with pytest.raises(FileNotFoundError):
        extract_zip(Path("tests/fixtures/nonexistent.cbz"))


def test_corrupt_cbz(tmp_path: Path):
    corrupt = tmp_path / "corrupt.cbz"
    corrupt.write_bytes(b"not a zip file")
    with pytest.raises(zipfile.BadZipFile):
        extract_zip(corrupt)


def test_compute_archive_hash(test_cbz_path: Path):
    h = compute_archive_hash(test_cbz_path)
    assert len(h) == 64
    assert all(c in "0123456789abcdef" for c in h)


def test_nested_subdirectories_no_collision(tmp_path: Path):
    cbz = tmp_path / "multi_chapter.cbz"
    with zipfile.ZipFile(cbz, "w") as zf:
        zf.writestr("ch10/001.png", _make_png_bytes(color=(0, 0, 255)))
        zf.writestr("ch1/001.png", _make_png_bytes(color=(255, 0, 0)))
        zf.writestr("ch2/001.png", _make_png_bytes(color=(0, 255, 0)))

    images = extract_zip(cbz)
    assert [p.name for p in images] == [
        "ch1__001.png",
        "ch2__001.png",
        "ch10__001.png",
    ]
    assert len({p for p in images}) == 3
    assert all(p.exists() for p in images)


def test_lossless_fast_path_preserves_raw_bytes(tmp_path: Path):
    raw_png = _make_png_bytes(32, 32, (12, 34, 56))
    cbz = tmp_path / "lossless.cbz"
    with zipfile.ZipFile(cbz, "w") as zf:
        zf.writestr("page_01.png", raw_png)

    images = extract_zip(cbz)
    assert len(images) == 1
    assert images[0].read_bytes() == raw_png


def test_exif_orientation_transposes_image(tmp_path: Path):
    buf = io.BytesIO()
    img = Image.new("RGB", (40, 20), (100, 150, 200))
    exif = img.getexif()
    exif[0x0112] = 6  # Rotate 90 CW -> transposed size becomes (20, 40)
    img.save(buf, format="JPEG", exif=exif.tobytes())

    cbz = tmp_path / "rotated.cbz"
    with zipfile.ZipFile(cbz, "w") as zf:
        zf.writestr("001.jpg", buf.getvalue())

    images = extract_zip(cbz)
    assert len(images) == 1
    with Image.open(images[0]) as out:
        assert out.size == (20, 40)


# ── CBR extraction tests ──────────────────────────────────────────


def test_extracts_cbr_three_images(test_cbr_path: Path):
    images = extract_cbr(test_cbr_path)
    assert len(images) == 3
    for img in images:
        assert img.suffix.lower() in {".jpg", ".jpeg", ".png"}
        assert img.exists()


def test_cbr_corrupt_raises(tmp_path: Path):
    corrupt = tmp_path / "corrupt.cbr"
    corrupt.write_bytes(b"this is not a rar archive")
    with pytest.raises(Exception) as exc_info:
        extract_cbr(corrupt)
    msg = str(exc_info.value).lower()
    assert any(word in msg for word in ("rar", "cbr", "valid", "not"))


def test_cbr_missing_file():
    with pytest.raises(FileNotFoundError):
        extract_cbr(Path("tests/fixtures/nonexistent.cbr"))


# ── Dispatcher tests ──────────────────────────────────────────────


def test_dispatcher_zip(test_cbz_path: Path):
    images = extract_archive(test_cbz_path)
    assert len(images) == 3
    for img in images:
        assert img.exists()


def test_dispatcher_cbr(test_cbr_path: Path):
    images = extract_archive(test_cbr_path)
    assert len(images) == 3
    for img in images:
        assert img.exists()


def test_dispatcher_unsupported():
    unsupported = Path("tests/fixtures/minimal.pdf")
    with pytest.raises(ValueError, match="Unsupported archive format"):
        extract_archive(unsupported)
