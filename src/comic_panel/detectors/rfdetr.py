"""RF-DETR ONNX panel detector backend with DirectML/CUDA/ROCm/CPU support."""

from collections.abc import Callable
import os
from pathlib import Path

from huggingface_hub import hf_hub_download
import numpy as np
import onnxruntime as ort
from PIL import Image

from comic_panel.constants import (
    DEFAULT_RFDETR_CONF,
    MIN_PANEL_SIZE,
    RFDETR_HF_FILENAME,
    RFDETR_HF_REPO,
    get_cache_dir,
)
from comic_panel.types import PageResult, Panel

INPUT_SIZE: int = 576
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
PANEL_CLASS_ID: int = 1
RFDETR_IOU_THRESHOLD: float = 0.7

_AUTO_PROVIDER_PRIORITY: tuple[str, ...] = (
    "CUDAExecutionProvider",
    "DmlExecutionProvider",
    "ROCMExecutionProvider",
    "CPUExecutionProvider",
)

_DEVICE_TO_PROVIDER: dict[str, str] = {
    "cuda": "CUDAExecutionProvider",
    "dml": "DmlExecutionProvider",
    "directml": "DmlExecutionProvider",
    "rocm": "ROCMExecutionProvider",
    "cpu": "CPUExecutionProvider",
}

_PROVIDER_LABELS: dict[str, str] = {
    "CUDAExecutionProvider": "CUDA",
    "DmlExecutionProvider": "DirectML",
    "ROCMExecutionProvider": "ROCm",
    "CPUExecutionProvider": "CPU",
}

_sessions: dict[tuple[Path, tuple[str, ...]], ort.InferenceSession] = {}


def format_provider_name(provider: str) -> str:
    """Return a short human-readable label for an ONNX Runtime execution provider."""
    return _PROVIDER_LABELS.get(provider, provider)


def ensure_rfdetr_model(model_path: Path | None = None) -> Path:
    """Ensure the RF-DETR ONNX model exists locally, downloading from HF if needed.

    - If ``model_path`` is explicitly provided and missing, raises ``FileNotFoundError``.
    - If ``SUIKIRE_MODEL_PATH`` is set and missing, raises ``FileNotFoundError``.
    - Otherwise, downloads ``RFDETR_HF_FILENAME`` from ``RFDETR_HF_REPO`` into
      ``get_cache_dir() / "models"`` when absent.
    """
    if model_path is not None:
        if not model_path.is_file():
            raise FileNotFoundError(
                f"RF-DETR model file '{model_path}' not found."
            )
        return model_path

    env_path = os.environ.get("SUIKIRE_MODEL_PATH")
    if env_path:
        resolved_env = Path(env_path)
        if not resolved_env.is_file():
            raise FileNotFoundError(
                f"RF-DETR model file '{resolved_env}' (from SUIKIRE_MODEL_PATH) not found."
            )
        return resolved_env

    target = get_cache_dir() / "models" / RFDETR_HF_FILENAME
    if target.is_file():
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
        repo_id=RFDETR_HF_REPO,
        filename=RFDETR_HF_FILENAME,
        local_dir=str(target.parent),
    )
    return Path(downloaded)


def select_onnx_providers(device: str = "auto") -> list[str]:
    """Select ordered ONNX Runtime execution providers for the requested device.

    Supported ``device`` values: ``"auto"``, ``"cuda"``, ``"dml"`` (or
    ``"directml"``), ``"rocm"``, and ``"cpu"``.
    """
    normalized = device.strip().lower()
    available = ort.get_available_providers()

    if normalized == "auto":
        selected = [p for p in _AUTO_PROVIDER_PRIORITY if p in available]
        return selected if selected else ["CPUExecutionProvider"]

    provider = _DEVICE_TO_PROVIDER.get(normalized)
    if provider is None:
        raise ValueError(
            f"Unsupported device '{device}'. Choose from: auto, cuda, dml, rocm, cpu."
        )

    if provider == "CPUExecutionProvider":
        return ["CPUExecutionProvider"]

    if provider not in available:
        avail_str = ", ".join(available) if available else "none"
        raise RuntimeError(
            f"Requested ONNX execution provider '{provider}' for device='{device}' "
            f"is not available. Available providers: {avail_str}."
        )

    if "CPUExecutionProvider" in available:
        return [provider, "CPUExecutionProvider"]
    return [provider]


def _get_session(
    model_path: Path | None = None,
    device: str = "auto",
) -> tuple[ort.InferenceSession, str]:
    """Load and cache an ONNX Runtime InferenceSession for ``(model_path, providers)``."""
    resolved = ensure_rfdetr_model(model_path).resolve()
    providers = select_onnx_providers(device)
    key = (resolved, tuple(providers))

    if key not in _sessions:
        _sessions[key] = ort.InferenceSession(str(resolved), providers=providers)

    sess = _sessions[key]
    active_providers = sess.get_providers()
    active_provider = active_providers[0] if active_providers else "CPUExecutionProvider"
    return sess, active_provider


def get_active_provider(
    model_path: Path | None = None,
    device: str = "auto",
) -> str:
    """Return the active ONNX execution provider name for the configured session."""
    _, active_provider = _get_session(model_path=model_path, device=device)
    return active_provider


def preprocess(img: Image.Image) -> np.ndarray:
    """Resize image to 576x576 (stretch), apply ImageNet normalization, return NCHW float32."""
    rgb = img.convert("RGB")
    resized = rgb.resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    arr = np.transpose(arr, (2, 0, 1))  # HWC -> CHW
    return np.ascontiguousarray(arr[None, ...], dtype=np.float32)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))


def postprocess(
    dets: np.ndarray,
    labels: np.ndarray,
    orig_w: int,
    orig_h: int,
    conf: float = DEFAULT_RFDETR_CONF,
) -> list[Panel]:
    """Convert RF-DETR ONNX outputs to pixel-space ``Panel`` boxes.

    ``dets`` has shape ``[1, N, 4]`` in normalized ``(cx, cy, w, h)``.
    ``labels`` has shape ``[1, N, C]`` logits where channel 1 is ``panel``.
    """
    boxes = dets[0]
    panel_scores = _sigmoid(labels[0, :, PANEL_CLASS_ID])

    keep = np.where(panel_scores >= conf)[0]
    order = keep[np.argsort(-panel_scores[keep])]

    panels: list[Panel] = []
    for idx in order:
        cx, cy, bw, bh = boxes[idx]
        x1 = max(0.0, min(float(orig_w), float(cx - bw / 2.0) * orig_w))
        y1 = max(0.0, min(float(orig_h), float(cy - bh / 2.0) * orig_h))
        x2 = max(0.0, min(float(orig_w), float(cx + bw / 2.0) * orig_w))
        y2 = max(0.0, min(float(orig_h), float(cy + bh / 2.0) * orig_h))

        ix1 = int(round(x1))
        iy1 = int(round(y1))
        ix2 = int(round(x2))
        iy2 = int(round(y2))
        pw = max(0, min(orig_w - ix1, ix2 - ix1))
        ph = max(0, min(orig_h - iy1, iy2 - iy1))
        if pw <= 0 or ph <= 0:
            continue

        panels.append(
            Panel(
                x=ix1,
                y=iy1,
                w=pw,
                h=ph,
                conf=round(float(panel_scores[idx]), 4),
            )
        )

    return panels


def detect_rfdetr(
    image_paths: list[Path],
    conf: float = DEFAULT_RFDETR_CONF,
    model_path: Path | None = None,
    device: str = "auto",
    rtl: bool = False,
    on_progress: Callable[[int, int], None] | None = None,
) -> tuple[list[PageResult], str]:
    """Detect comic panels using the RF-DETR ONNX backend.

    Returns ``(page_results, active_provider)`` where ``active_provider`` is the
    ONNX Runtime execution provider name (e.g. ``"DmlExecutionProvider"``).
    """
    from comic_panel.detect import _remove_overlapping, sort_panels

    sess, active_provider = _get_session(model_path=model_path, device=device)
    input_name = sess.get_inputs()[0].name
    output_names = [o.name for o in sess.get_outputs()]

    page_results: list[PageResult] = []
    total = len(image_paths)

    for idx, img_path in enumerate(image_paths):
        with Image.open(img_path) as img:
            orig_w, orig_h = img.size
            inp = preprocess(img)

        outs = sess.run(output_names, {input_name: inp})
        out_map = dict(zip(output_names, outs))
        dets = out_map.get("dets", outs[0])
        labels = out_map.get("labels", outs[1])

        panels = postprocess(dets, labels, orig_w, orig_h, conf=conf)
        panels = [p for p in panels if p.w >= MIN_PANEL_SIZE and p.h >= MIN_PANEL_SIZE]
        panels = _remove_overlapping(panels, iou_threshold=RFDETR_IOU_THRESHOLD)

        if not panels:
            panels = [Panel(x=0, y=0, w=orig_w, h=orig_h, conf=0.0)]

        panels = sort_panels(panels, rtl=rtl, page_w=orig_w, page_h=orig_h)

        if len(panels) == 1 and panels[0].conf > 0.0:
            panels[0] = Panel(x=0, y=0, w=orig_w, h=orig_h, conf=panels[0].conf)

        page_results.append(
            PageResult(
                filename=img_path.name,
                size=[orig_w, orig_h],
                panels=panels,
            )
        )

        if on_progress is not None:
            on_progress(idx + 1, total)

    return page_results, active_provider
