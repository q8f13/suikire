"""YOLO panel detection module with format conversion and reading-order sorting."""

from collections.abc import Callable
from pathlib import Path

from PIL import Image
from ultralytics import YOLO

from comic_panel.constants import DEFAULT_CONF, MIN_PANEL_SIZE, resolve_model_path
from comic_panel.extract import compute_file_hash
from comic_panel.types import PageResult, Panel

_models: dict[Path, YOLO] = {}


def _remove_overlapping(panels: list[Panel]) -> list[Panel]:
    """Remove overlapping panels, keeping the one with higher confidence.

    When two bounding boxes significantly overlap, the lower-confidence
    detection is discarded. Overlap threshold: 50% by min-area ratio.
    """
    if len(panels) <= 1:
        return panels

    sorted_panels = sorted(panels, key=lambda p: p.conf, reverse=True)
    kept: list[Panel] = []

    for candidate in sorted_panels:
        duplicate = False
        for existing in kept:
            ix = max(candidate.x, existing.x)
            iy = max(candidate.y, existing.y)
            iw = min(candidate.x + candidate.w, existing.x + existing.w) - ix
            ih = min(candidate.y + candidate.h, existing.y + existing.h) - iy
            if iw <= 0 or ih <= 0:
                continue
            intersection = iw * ih
            min_area = min(candidate.w * candidate.h, existing.w * existing.h)
            if min_area > 0 and intersection / min_area > 0.5:
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)

    return kept


def sort_panels(panels: list[Panel], rtl: bool = False) -> list[Panel]:
    """Reorder panels for comic reading: top-to-bottom, then LTR or RTL.

    Uses center-y overlap grouping: adjacent panels in center-y order are
    considered same row if their vertical overlap exceeds 50% of the
    shorter panel's height.
    """
    if len(panels) <= 1:
        return list(panels)

    by_cy = sorted(panels, key=lambda p: p.y + p.h / 2)

    rows: list[list[Panel]] = []
    current = [by_cy[0]]
    for i in range(1, len(by_cy)):
        prev = current[-1]
        curr = by_cy[i]
        overlap = min(prev.y + prev.h, curr.y + curr.h) - max(prev.y, curr.y)
        min_h = min(prev.h, curr.h)
        if overlap > min_h * 0.5:
            current.append(curr)
        else:
            rows.append(current)
            current = [curr]
    rows.append(current)

    # Split spanning panels taller than 1.6x row median height
    refined: list[list[Panel]] = []
    for row in rows:
        if len(row) <= 1:
            refined.append(row)
            continue
        heights = sorted(p.h for p in row)
        med_h = heights[len(heights) // 2]
        split = 0
        for i, p in enumerate(row):
            if p.h <= med_h * 1.6:
                break
            split = i + 1
        if 0 < split < len(row):
            refined.append(row[:split])
            refined.append(row[split:])
        else:
            refined.append(row)
    rows = refined

    # Split by vertical gaps > 1.5x row median height
    refined = []
    for row in rows:
        if len(row) <= 1:
            refined.append(row)
            continue
        by_y = sorted(row, key=lambda p: p.y)
        heights = sorted(p.h for p in by_y)
        med_h = heights[len(heights) // 2]
        gap_threshold = med_h * 1.5
        start = 0
        for i in range(1, len(by_y)):
            gap = by_y[i].y - (by_y[i - 1].y + by_y[i - 1].h)
            if gap > gap_threshold:
                refined.append(by_y[start:i])
                start = i
        refined.append(by_y[start:])
    rows = refined

    for row in rows:
        if rtl:
            row.sort(key=lambda p: (-round((p.x + p.w) / 10), p.y))
        else:
            row.sort(key=lambda p: (round(p.x / 10), p.y))

    return [p for row in rows for p in row]


def _sort_panels_manga(
    panels: list[Panel], page_w: int = 0, page_h: int = 0
) -> list[Panel]:
    """Backwards-compatible alias for RTL manga panel sorting."""
    return sort_panels(panels, rtl=True)


def _get_model(model_path: Path | None = None) -> YOLO:
    """Load and cache the YOLO model for a given weights path."""
    resolved = resolve_model_path(model_path).resolve()
    if resolved not in _models:
        if not resolved.is_file():
            raise FileNotFoundError(
                f"Model file '{resolved}' not found. "
                "Provide --model, set SUIKIRE_MODEL_PATH, or place best.pt in the current directory."
            )
        _models[resolved] = YOLO(str(resolved))
    return _models[resolved]


def detect_panels(
    image_paths: list[Path],
    conf: float = DEFAULT_CONF,
    model_path: Path | None = None,
    rtl: bool = False,
    on_progress: Callable[[int, int], None] | None = None,
) -> list[PageResult]:
    """Detect comic panels in a list of images using YOLO.

    Converts YOLO xyxy [x1, y1, x2, y2] to kumiko xywh [x, y, w, h].
    For images with no detections, returns a single full-page panel.
    """
    model = _get_model(model_path)
    page_results: list[PageResult] = []
    total = len(image_paths)

    for idx, img_path in enumerate(image_paths):
        result = model.predict(
            source=str(img_path),
            conf=conf,
            verbose=False,
        )[0]

        with Image.open(img_path) as img:
            w, h = img.size

        if result.boxes is None or len(result.boxes) == 0:
            panels = [Panel(x=0, y=0, w=w, h=h, conf=0.0)]
        else:
            panels = []
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf_val = float(box.conf.item())
                panels.append(
                    Panel(
                        x=int(x1),
                        y=int(y1),
                        w=int(x2 - x1),
                        h=int(y2 - y1),
                        conf=round(conf_val, 4),
                    )
                )

        panels = [p for p in panels if p.w >= MIN_PANEL_SIZE and p.h >= MIN_PANEL_SIZE]
        panels = _remove_overlapping(panels)

        if not panels:
            panels = [Panel(x=0, y=0, w=w, h=h, conf=0.0)]

        panels = sort_panels(panels, rtl=rtl)

        if len(panels) == 1 and panels[0].conf > 0.0:
            panels[0] = Panel(x=0, y=0, w=w, h=h, conf=panels[0].conf)

        page_results.append(
            PageResult(
                filename=img_path.name,
                size=[w, h],
                panels=panels,
            )
        )

        if on_progress is not None:
            on_progress(idx + 1, total)

    return page_results


def compute_model_hash(model_path: Path | None = None) -> str:
    """Compute streaming SHA-256 hash of the model file for cache invalidation."""
    resolved = resolve_model_path(model_path)
    if not resolved.is_file():
        raise FileNotFoundError(
            f"Model file '{resolved}' not found. "
            "Provide --model, set SUIKIRE_MODEL_PATH, or place best.pt in the current directory."
        )
    return compute_file_hash(resolved)
