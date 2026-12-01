"""OpenRouter VLM backend — calls a remote vision model for bounding-box detection."""

from __future__ import annotations

import os

import requests
from PIL import Image

from ..roi import (
    BBox, img_to_data_url, parse_bounding_box_json, normalize_box_1000, crop_roi,
)
from . import ROIResult

_GROUNDING_PROMPT = (
    "Output the bounding box of the single most relevant region for this question: {prompt}\n"
    "Return ONLY a JSON object with keys 'bbox_2d' ([x1,y1,x2,y2] in 0-1000 scale) and 'label'."
)
_GROUNDING_SYSTEM = "You locate regions of interest in images. Return only valid JSON, no extra text."


class OpenRouterVLM:
    def __init__(
        self,
        model: str = "qwen/qwen3-vl-32b-instruct",
        api_key: str | None = None,
        api_url: str = "https://openrouter.ai/api/v1/chat/completions",
    ) -> None:
        self.model = model
        self.api_key = api_key or os.environ["OPENROUTER_API_KEY"]
        self.api_url = api_url

    def _call(
        self,
        text: str,
        images: list[str | Image.Image],
        system: str | None = None,
    ) -> str:
        content: list[dict] = [{"type": "text", "text": text}]
        for img in images:
            content.append({"type": "image_url", "image_url": {"url": img_to_data_url(img)}})

        messages: list[dict] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": content})

        resp = requests.post(
            self.api_url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={"model": self.model, "messages": messages},
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()

    def detect_roi(
        self,
        image: str | Image.Image,
        prompt: str,
        extra_images: list[str | Image.Image] | None = None,
    ) -> ROIResult:
        img = Image.open(image) if isinstance(image, str) else image

        raw = self._call(
            text=_GROUNDING_PROMPT.format(prompt=prompt),
            images=[image] + (extra_images or []),
            system=_GROUNDING_SYSTEM,
        )
        print(f"[VLM:openrouter] raw={raw}")

        parsed = parse_bounding_box_json(raw)
        raw_box: list[int] = parsed[0]["bbox_2d"]
        label: str = parsed[0].get("label", "")
        bbox: BBox = normalize_box_1000(img, (raw_box[0], raw_box[1], raw_box[2], raw_box[3]))
        print(f"[VLM:openrouter] bbox={bbox} label={label}")

        return ROIResult(crop=crop_roi(img, bbox), bbox=bbox, label=label)
