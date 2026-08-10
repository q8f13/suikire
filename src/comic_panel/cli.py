"""CLI entry point for Comic Panel Reader."""

import hashlib
import datetime
from pathlib import Path

import typer
import uvicorn

from comic_panel.constants import DEFAULT_CONF, DEFAULT_PORT, MODEL_PATH
from comic_panel.extract import extract_archive
from comic_panel.cache import load_cache, save_cache
from comic_panel.detect import detect_panels, compute_model_hash
from comic_panel.types import CacheEntry

app = typer.Typer()


@app.command()
def main(
    cbz_path: Path = typer.Argument(..., help="Path to the comic archive (.cbz, .zip, .cbr)"),
    conf: float = typer.Option(
        DEFAULT_CONF, "--conf", help="YOLO confidence threshold (0.0-1.0)"
    ),
    port: int = typer.Option(
        DEFAULT_PORT, "--port", help="Reader server port"
    ),
    no_cache: bool = typer.Option(
        False, "--no-cache", help="Skip cache, force re-detection"
    ),
    rtl: bool = typer.Option(
        False, "--rtl", help="Right-to-left reading mode"
    ),
) -> None:
    """Suikire — extract pages, detect panels, host local reader."""

    # Validate conf range
    if not 0.0 <= conf <= 1.0:
        typer.echo(f"Error: --conf must be between 0.0 and 1.0, got {conf}", err=True)
        raise typer.Exit(code=1)

    # Validate supported format
    allowed = {".cbz", ".zip", ".cbr"}
    if cbz_path.suffix.lower() not in allowed:
        typer.echo(f"Error: unsupported format '{cbz_path.suffix}'. Supported: .cbz, .zip, .cbr", err=True)
        raise typer.Exit(code=1)

    # Validate archive exists
    if not cbz_path.is_file():
        typer.echo(f"Error: archive file not found: {cbz_path}", err=True)
        raise typer.Exit(code=1)

    typer.echo(f"Processing: {cbz_path.name}")

    # Extract archive
    typer.echo("Extracting pages...")
    try:
        images = extract_archive(cbz_path)
    except Exception as e:
        typer.echo(f"Error extracting archive: {e}", err=True)
        raise typer.Exit(code=1)

    typer.echo(f"  {len(images)} pages extracted")

    # Compute model hash
    model_hash = compute_model_hash()

    # Check cache
    if not no_cache:
        cached = load_cache(cbz_path, model_hash)
        if cached is not None:
            typer.echo("  Using cached panel data")
            pages = cached.pages
        else:
            typer.echo("  No valid cache — running detection...")
            pages = _detect_and_cache(images, conf, cbz_path, model_hash)
    else:
        typer.echo("  Cache disabled — running detection...")
        pages = _detect_and_cache(images, conf, cbz_path, model_hash)

    # Start server
    typer.echo(f"Starting reader on http://127.0.0.1:{port}")
    typer.echo("Press Ctrl+C to stop")

    # Set module-level state for server
    import comic_panel.server as server
    server.pages_data = pages
    server.rtl_mode = rtl
    server.extraction_dir = images[0].parent if images else None

    try:
        uvicorn.run(
            server.app,
            host="127.0.0.1",
            port=port,
            log_level="info",
        )
    except OSError as e:
        if "in use" in str(e).lower() or "address" in str(e).lower():
            typer.echo(
                f"Error: Port {port} is already in use. Use --port to choose another.",
                err=True,
            )
        else:
            typer.echo(f"Error starting server: {e}", err=True)
        raise typer.Exit(code=1)


def _detect_and_cache(
    images: list[Path], conf: float, cbz_path: Path, model_hash: str
) -> list:
    """Run detection and save to cache."""
    pages = detect_panels(images, conf=conf)
    entry = CacheEntry(
        model_hash=model_hash,
        pages=pages,
        created_at=datetime.datetime.now().isoformat(),
    )
    save_cache(cbz_path, entry)
    return pages


if __name__ == "__main__":
    app()
