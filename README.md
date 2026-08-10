# Suikire

![](./res/icon.jpg)

A CLI tool for reading manga/comic CBZ files panel-by-panel with YOLO-based panel detection and a local web reader.

## How It Works

```
suikire path/to/comic.cbz
```

1. **Extract** — unpacks the comic archive (CBZ, ZIP, CBR), flattens images
2. **Sort** — natural sort for proper page ordering
3. **Detect** — YOLOv12 model finds panel bounding boxes, converts to Kumiko-compatible format
4. **Cache** — stores results as JSON with model-hash invalidation
5. **Read** — launches a local web reader at `http://127.0.0.1:8000`

## Usage

```bash
# Basic usage
uv run suikire example.cbz

# Read a CBR (RAR) file
uv run suikire example.cbr --port 8999

# Custom port and confidence threshold
uv run suikire example.cbz --port 8999 --conf 0.5

# Manga mode (right-to-left reading)
uv run suikire example.cbz --rtl

# Skip cache, force re-detection
uv run suikire example.cbz --no-cache
```

Keyboard shortcuts in the reader: left/right arrows for prev/next, `p` to toggle page/panel mode.

## Project Structure

```
src/comic_panel/
    cli.py        # typer CLI entry point
    extract.py    # Archive extraction (CBZ, ZIP, CBR)
    sort.py       # natural sort for page ordering
    detect.py     # YOLO panel detection (xyxy to xywh, manga sort)
    cache.py      # JSON cache with model-hash invalidation
    server.py     # FastAPI reader server
    reader.py     # HTML template with inline panel JSON
    static/       # Kumiko reader frontend (reader.js, style.css, jQuery)
tests/            # pytest test suite
```

## Installation

```bash
git clone https://github.com/q8f13/suikire.git && cd suikire
uv sync
```

The YOLO model file (`best.pt`) is not included in the repository due to size.
[Download it from Hugging Face](https://huggingface.co/mosesb/best-comic-panel-detection/tree/main) and place it in the project root before use.

### CBR Support (RAR archives)

CBR files require `unrar` to be installed on your system:

- **Windows**: Download from [rarlab.com](https://www.rarlab.com/download.htm) and add to PATH
- **macOS**: `brew install unrar`
- **Linux**: `apt install unrar` / `dnf install unrar`

If unrar is not found, a clear error message will be displayed.

## Credits & Licensing

### Panel Detection Model

The YOLOv12 model (`best.pt`) is from [best-comic-panel-detection](https://huggingface.co/mosesb/best-comic-panel-detection) by mosesb, licensed under **Apache 2.0**.

### Reader Frontend

The reader interface (`reader.js`, `style.css`) is from [Kumiko, the Comics Cutter](https://github.com/njean42/kumiko) by njean42, licensed under **AGPL-3.0**. Only the frontend static files are used — all panel detection is done by our own YOLO pipeline.

### This Project

Licensed under **GNU AGPL-3.0** to comply with Kumiko's copyleft license (AGPL-3.0).

## Roadmap

- [x] **More archive format support** — CBZ, ZIP, CBR done; 7z, PDF pending
- [ ] **Streaming panel detection** — process pages on-demand instead of all upfront
- [ ] **Improve irregular panel detection** — may add postprocessing or switch to alternative panel extraction solutions in the future
- [ ] **Manga organization UX** — library view, series grouping, reading progress tracking
- [ ] **Two-page spread detection** — auto-detect and handle double-page layouts
- [ ] **Performance** — GPU acceleration, parallel page processing, incremental cache
- [ ] **Configurable hotkeys & themes** — user-customizable keyboard shortcuts and dark/light themes
- [ ] **Multi-language UI** — i18n support for reader interface
