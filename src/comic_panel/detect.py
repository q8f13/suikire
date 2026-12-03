"""Panel detection module with RF-DETR/YOLO backends, IoU dedup, and spread-aware sorting."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

from PIL import Image

from comic_panel.constants import (
    DEFAULT_DETECTOR,
    MIN_PANEL_SIZE,
    SUPPORTED_DETECTORS,
    resolve_default_conf,
    resolve_model_path,
)
from comic_panel.detectors.rfdetr import detect_rfdetr, ensure_rfdetr_model
from comic_panel.extract import compute_file_hash
from comic_panel.types import PageResult, Panel

_models: dict[Path, Any] = {}

SPREAD_ASPECT_RATIO: float = 1.15
YOLO_IOU_THRESHOLD: float = 0.5


def _remove_overlapping(
    panels: list[Panel],
    iou_threshold: float = YOLO_IOU_THRESHOLD,
) -> list[Panel]:
    """Remove duplicate overlapping panels using IoU, keeping higher confidence.

    Two panels are considered duplicates when ``intersection / union > iou_threshold``.
    Using IoU (instead of intersection / min_area) preserves legitimate inset panels
    that sit inside a larger panel.
    """
    if len(panels) <= 1:
        return panels

    sorted_panels = sorted(panels, key=lambda p: p.conf, reverse=True)
    kept: list[Panel] = []

    for candidate in sorted_panels:
        duplicate = False
        area_c = candidate.w * candidate.h
        for existing in kept:
            ix = max(candidate.x, existing.x)
            iy = max(candidate.y, existing.y)
            iw = min(candidate.x + candidate.w, existing.x + existing.w) - ix
            ih = min(candidate.y + candidate.h, existing.y + existing.h) - iy
            if iw <= 0 or ih <= 0:
                continue
            intersection = iw * ih
            union = area_c + (existing.w * existing.h) - intersection
            if union > 0 and intersection / union > iou_threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)

    return kept


def _find_horizontal_cut(panels: list[Panel]) -> tuple[list[Panel], list[Panel]] | None:
    """Find a clean horizontal split separating top panels from bottom panels."""
    by_top = sorted(panels, key=lambda p: (p.y, p.y + p.h))
    max_bottom = by_top[0].y + by_top[0].h
    min_h = by_top[0].h

    for i in range(1, len(by_top)):
        curr = by_top[i]
        tol = min(min_h, curr.h) * 0.15
        if curr.y >= max_bottom - tol:
            return by_top[:i], by_top[i:]
        max_bottom = max(max_bottom, curr.y + curr.h)
        min_h = min(min_h, curr.h)
    return None


def _find_vertical_cut(panels: list[Panel]) -> tuple[list[Panel], list[Panel]] | None:
    """Find a clean vertical split separating left panels from right panels."""
    by_left = sorted(panels, key=lambda p: (p.x, p.x + p.w))
    max_right = by_left[0].x + by_left[0].w
    min_w = by_left[0].w

    for i in range(1, len(by_left)):
        curr = by_left[i]
        tol = min(min_w, curr.w) * 0.15
        if curr.x >= max_right - tol:
            return by_left[:i], by_left[i:]
        max_right = max(max_right, curr.x + curr.w)
        min_w = min(min_w, curr.w)
    return None


def _sort_single_page(panels: list[Panel], rtl: bool = False) -> list[Panel]:
    """Reorder panels on a single page using Recursive X-Y Cut (BSP tree).

    Prefers clean horizontal cuts (top-to-bottom), then clean vertical cuts
    (right-to-left for manga or left-to-right for western comics). This
    guarantees that stacked panels beside a tall side panel always stay in
    strict top-to-bottom order regardless of horizontal width differences.
    """
    if len(panels) <= 1:
        return list(panels)

    h_cut = _find_horizontal_cut(panels)
    if h_cut is not None:
        top, bottom = h_cut
        return _sort_single_page(top, rtl=rtl) + _sort_single_page(bottom, rtl=rtl)

    v_cut = _find_vertical_cut(panels)
    if v_cut is not None:
        left, right = v_cut
        if rtl:
            return _sort_single_page(right, rtl=rtl) + _sort_single_page(left, rtl=rtl)
        return _sort_single_page(left, rtl=rtl) + _sort_single_page(right, rtl=rtl)

    # Fallback for interlocking/inset panels where no clean XY cut exists:
    # sort top-to-bottom first, breaking vertical ties by reading direction.
    if rtl:
        return sorted(panels, key=lambda p: (round(p.y / 20), -(p.x + p.w)))
    return sorted(panels, key=lambda p: (round(p.y / 20), p.x))


def _is_spanning_spread_panel(panel: Panel, page_w: int, mid_x: float) -> bool:
    """Return True if ``panel`` is a full-width spanning panel crossing the center gutter."""
    left_reach = mid_x - panel.x
    right_reach = (panel.x + panel.w) - mid_x
    return (
        panel.w >= page_w * 0.60
        and left_reach >= page_w * 0.10
        and right_reach >= page_w * 0.10
    )


def _sort_spread_band(band: list[Panel], mid_x: float, rtl: bool) -> list[Panel]:
    """Sort one vertical band of a 2-page spread: one half completely before the other."""
    if not band:
        return []
    left_half = [p for p in band if (p.x + p.w / 2.0) < mid_x]
    right_half = [p for p in band if (p.x + p.w / 2.0) >= mid_x]

    left_sorted = _sort_single_page(left_half, rtl=rtl)
    right_sorted = _sort_single_page(right_half, rtl=rtl)

    if rtl:
        return right_sorted + left_sorted
    return left_sorted + right_sorted


def sort_panels(
    panels: list[Panel],
    rtl: bool = False,
    page_w: int = 0,
    page_h: int = 0,
) -> list[Panel]:
    """Reorder panels for comic reading: top-to-bottom, then LTR or RTL.

    When ``page_w > 0 and page_h > 0 and page_w / page_h >= 1.15`` (a wide
    2-page spread), full-width spanning panels crossing the center gutter
    (``mid_x = page_w / 2``) partition the spread into vertical bands. Within
    each band, one page half is sorted completely before the other (right then
    left for ``rtl=True``; left then right for ``rtl=False``).
    """
    if len(panels) <= 1:
        return list(panels)

    if page_w > 0 and page_h > 0 and (page_w / page_h) >= SPREAD_ASPECT_RATIO:
        mid_x = page_w / 2.0
        spanning = [p for p in panels if _is_spanning_spread_panel(p, page_w, mid_x)]
        regular = [p for p in panels if not _is_spanning_spread_panel(p, page_w, mid_x)]

        if not spanning:
            return _sort_spread_band(regular, mid_x=mid_x, rtl=rtl)

        spanning.sort(key=lambda p: (p.y + p.h / 2.0, p.y))

        bands: list[list[Panel]] = [[] for _ in range(len(spanning) + 1)]
        for p in regular:
            cy = p.y + p.h / 2.0
            band_idx = 0
            for s in spanning:
                if cy >= s.y + s.h / 2.0:
                    band_idx += 1
                else:
                    break
            bands[band_idx].append(p)

        ordered: list[Panel] = []
        for idx, s in enumerate(spanning):
            ordered.extend(_sort_spread_band(bands[idx], mid_x=mid_x, rtl=rtl))
            ordered.append(s)
        ordered.extend(_sort_spread_band(bands[-1], mid_x=mid_x, rtl=rtl))
        return ordered

    return _sort_single_page(panels, rtl=rtl)


def _sort_panels_manga(
    panels: list[Panel], page_w: int = 0, page_h: int = 0
) -> list[Panel]:
    """Backwards-compatible alias for RTL manga panel sorting."""
    return sort_panels(panels, rtl=True, page_w=page_w, page_h=page_h)


def _get_model(model_path: Path | None = None) -> Any:
    """Load and cache the YOLO model for a given weights path."""
    from ultralytics import YOLO

    resolved = resolve_model_path(model_path, detector="yolo").resolve()
    if resolved not in _models:
        if not resolved.is_file():
            raise FileNotFoundError(
                f"Model file '{resolved}' not found. "
                "Provide --model, set SUIKIRE_MODEL_PATH, or place best.pt in the current directory."
            )
        _models[resolved] = YOLO(str(resolved))
    return _models[resolved]


def _detect_yolo(
    image_paths: list[Path],
    conf: float,
    model_path: Path | None = None,
    rtl: bool = False,
    on_progress: Callable[[int, int], None] | None = None,
) -> list[PageResult]:
    """Detect comic panels using the legacy YOLO backend."""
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
        panels = _remove_overlapping(panels, iou_threshold=YOLO_IOU_THRESHOLD)

        if not panels:
            panels = [Panel(x=0, y=0, w=w, h=h, conf=0.0)]

        panels = sort_panels(panels, rtl=rtl, page_w=w, page_h=h)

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


def detect_panels(
    image_paths: list[Path],
    conf: float | None = None,
    model_path: Path | None = None,
    detector: str = DEFAULT_DETECTOR,
    device: str = "auto",
    rtl: bool = False,
    on_progress: Callable[[int, int], None] | None = None,
) -> list[PageResult]:
    """Detect comic panels in a list of images using the selected detector backend.

    Converts detector boxes to kumiko xywh ``[x, y, w, h]`` format.
    For images with no detections, returns a single full-page panel.
    """
    if detector not in SUPPORTED_DETECTORS:
        supported = ", ".join(sorted(SUPPORTED_DETECTORS))
        raise ValueError(f"Unsupported detector '{detector}'. Supported: {supported}")

    effective_conf = resolve_default_conf(detector) if conf is None else conf

    if detector == "rfdetr":
        pages, _provider = detect_rfdetr(
            image_paths,
            conf=effective_conf,
            model_path=model_path,
            device=device,
            rtl=rtl,
            on_progress=on_progress,
        )
        return pages

    return _detect_yolo(
        image_paths,
        conf=effective_conf,
        model_path=model_path,
        rtl=rtl,
        on_progress=on_progress,
    )


def compute_model_hash(
    model_path: Path | None = None,
    detector: str = DEFAULT_DETECTOR,
) -> str:
    """Compute streaming SHA-256 hash of the model file for cache invalidation."""
    if detector not in SUPPORTED_DETECTORS:
        supported = ", ".join(sorted(SUPPORTED_DETECTORS))
        raise ValueError(f"Unsupported detector '{detector}'. Supported: {supported}")

    if detector == "rfdetr":
        resolved = ensure_rfdetr_model(model_path)
        return compute_file_hash(resolved)

    resolved = resolve_model_path(model_path, detector="yolo")
    if not resolved.is_file():
        raise FileNotFoundError(
            f"Model file '{resolved}' not found. "
            "Provide --model, set SUIKIRE_MODEL_PATH, or place best.pt in the current directory."
        )
    return compute_file_hash(resolved)
