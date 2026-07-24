"""FastAPI server for Comic Panel Reader."""

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from comic_panel.reader import render_reader

app = FastAPI(title="Suikire")

# Module-level state set by CLI before server start
pages_data: list = []
rtl_mode: bool = False
extraction_dir: Path | None = None

# Mount static files
static_dir = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/", response_class=HTMLResponse)
async def reader():
    """Serve the panel-by-panel reader page."""
    return render_reader(pages_data, rtl=rtl_mode)


@app.get("/images/{filename}")
async def serve_image(filename: str):
    """Serve extracted page images by basename."""
    if extraction_dir is None:
        return HTMLResponse("No extraction directory configured", status_code=500)

    # Path traversal protection
    if ".." in filename or "/" in filename or "\\" in filename:
        return HTMLResponse("Invalid filename", status_code=400)

    file_path = extraction_dir / filename
    if not file_path.is_file():
        return HTMLResponse("Image not found", status_code=404)

    return FileResponse(file_path)


@app.get("/health")
async def health():
    return {"status": "ok"}
