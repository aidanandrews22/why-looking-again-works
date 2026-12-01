"""VLM abstraction for bounding-box detection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

from PIL import Image

from ..roi import BBox, normalize_box_1000

# Where a grounder's raw bbox_2d lives: Qwen2.5-VL emits pixels of its own resized input
# (mapped back by LocalVLM through the processor grid), Qwen3-VL emits a 0-1000 relative frame.
BBoxConvention = Literal["qwen25_absolute", "relative_1000", "absolute"]

GROUNDING_SYSTEM = (
    "You are a helpful assistant that outputs bounding box coordinates of relevant regions. "
    "Ensure the region encompasses the entire relevant area."
)
GROUNDING_TEXT = (
    "Output the bounding box coordinates of the single most relevant region in the image. "
    "Report in JSON format with keys 'bbox_2d' ([x1,y1,x2,y2]) and 'label'. "
    "Question: {prompt}"
)


def box_to_pixels(image: Image.Image, raw: BBox, convention: BBoxConvention) -> BBox:
    """Original-image pixels for conventions that need no model processor."""
    if convention == "relative_1000":
        return normalize_box_1000(image, raw)
    if convention == "absolute":
        return tuple(int(v) for v in raw)
    raise ValueError(f"{convention!r} needs the model's processor grid; use LocalVLM")


@dataclass
class ROIResult:
    crop: Image.Image
    bbox: BBox
    label: str


@runtime_checkable
class VLM(Protocol):
    def detect_roi(
        self,
        image: str | Image.Image,
        prompt: str,
        extra_images: list[str | Image.Image] | None = None,
    ) -> ROIResult: ...


_DEFAULTS: dict[str, str] = {
    "openrouter": "qwen/qwen3-vl-32b-instruct",
    # Local: any Qwen2.5-VL / Qwen3-VL HF id (e.g. Qwen3-VL-8B-Instruct-FP8, Thinking-FP8).
    "local": "Qwen/Qwen2.5-VL-7B-Instruct",
}


def create_vlm(
    backend: str,
    model: str = "",
    *,
    revision: str | None = None,
    local_files_only: bool = False,
    attention_run_dir: Path | None = None,
    attention_layers: str = "-1",
) -> VLM:
    resolved = model or _DEFAULTS.get(backend, "")
    if backend == "openrouter":
        from .openrouter import OpenRouterVLM
        return OpenRouterVLM(model=resolved)
    if backend == "local":
        from .local import LocalVLM
        return LocalVLM(
            model=resolved,
            revision=revision,
            local_files_only=local_files_only,
            attention_run_dir=attention_run_dir,
            attention_layers=attention_layers,
        )
    raise ValueError(f"Unknown VLM backend: {backend!r}")
