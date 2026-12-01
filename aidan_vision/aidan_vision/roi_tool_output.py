"""ROI tool-output policy for clean treatments and leakage ablations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .roi import BBox

RoiOutputMode = Literal["full", "crop_only", "label_only", "bbox_only", "prompt_only"]


@dataclass(frozen=True)
class RoiToolPayload:
    """Text/image policy for one ROI tool response."""

    text: str
    include_image: bool


def build_roi_tool_payload(
    *,
    prompt: str,
    source: str,
    bbox: BBox,
    label: str,
    mode: RoiOutputMode,
) -> RoiToolPayload:
    """Return the non-image payload for a registered ROI condition."""

    if mode == "full":
        return RoiToolPayload(
            text=f"ROI extracted for '{prompt}'. Source: {source}. Bbox: {bbox}. Label: {label}.",
            include_image=True,
        )
    if mode == "crop_only":
        return RoiToolPayload(text="ROI image returned.", include_image=True)
    if mode == "label_only":
        return RoiToolPayload(text=f"Detector label: {label}.", include_image=False)
    if mode == "bbox_only":
        return RoiToolPayload(text=f"Detector bbox: {bbox}.", include_image=False)
    if mode == "prompt_only":
        return RoiToolPayload(text=f"ROI request: {prompt}.", include_image=False)
    raise ValueError(f"Unknown ROI output mode: {mode}")
