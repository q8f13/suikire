"""CBZ extraction module — ZIP-based comic archive handling."""

import hashlib
import zipfile
from pathlib import Path

from PIL import Image, ImageOps

from comic_panel.constants import CACHE_DIR, IMAGE_EXTENSIONS
from comic_panel.sort import natural_sort


def compute_archive_hash(archive_path: Path) -> str:
    """Compute SHA-256 hash of a comic archive file."""
    return hashlib.sha256(archive_path.read_bytes()).hexdigest()


def extract_zip(archive_path: Path) -> list[Path]:
    """Extract images from a ZIP-based comic archive to a persistent cache directory.

    Extracts all image files to .cache/<sha256>/extracted/, flattening
    any subdirectory structure. Applies EXIF orientation correction.
    Returns paths sorted by natural order.

    Args:
        archive_path: Path to the .cbz/.zip file.

    Returns:
        List of extracted image Path objects, sorted by natural order.

    Raises:
        FileNotFoundError: If the archive doesn't exist.
        zipfile.BadZipFile: If file is not a valid ZIP.
        ValueError: If the archive contains no valid image files.
    """
    if not archive_path.is_file():
        raise FileNotFoundError(f"Archive file not found: {archive_path}")

    archive_hash = compute_archive_hash(archive_path)
    extract_dir = CACHE_DIR / archive_hash / "extracted"

    # Idempotent: skip if already extracted
    if extract_dir.exists():
        images = sorted(
            [p for p in extract_dir.iterdir() if p.is_file()],
            key=lambda p: p.name,
        )
        if images:
            return natural_sort(images)

    extract_dir.mkdir(parents=True, exist_ok=True)

    try:
        with zipfile.ZipFile(archive_path, "r") as zf:
            entries = zf.namelist()
            image_entries = [
                e
                for e in entries
                if Path(e).suffix.lower() in IMAGE_EXTENSIONS
                and not e.endswith("/")
            ]

            if not image_entries:
                raise ValueError(
                    f"Archive contains no image files: {archive_path}"
                )

            extracted = []
            for entry_name in image_entries:
                basename = Path(entry_name).name
                dest = extract_dir / basename
                with zf.open(entry_name) as src:
                    img = Image.open(src)
                    img = ImageOps.exif_transpose(img)
                    img.save(dest)
                extracted.append(dest)

            return natural_sort(extracted)

    except zipfile.BadZipFile:
        raise zipfile.BadZipFile(
            f"Not a valid CBZ/ZIP file: {archive_path}"
        )
