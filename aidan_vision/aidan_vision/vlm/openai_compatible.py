"""Grounder behind any OpenAI-compatible chat endpoint (e.g. vLLM serving Qwen3-VL)."""

from __future__ import annotations

import os

from PIL import Image

from ..roi import BBox, crop_roi, img_to_data_url, parse_bounding_box_json
from . import GROUNDING_SYSTEM, GROUNDING_TEXT, BBoxConvention, ROIResult, box_to_pixels


class OpenAICompatibleVLM:
    def __init__(
        self,
        model: str,
        base_url: str,
        bbox_convention: BBoxConvention,
        api_key_env: str | None = None,
        max_new_tokens: int = 256,
        timeout_seconds: float = 600.0,
    ) -> None:
        from openai import OpenAI

        box_to_pixels(Image.new("RGB", (1, 1)), (0, 0, 1, 1), bbox_convention)  # reject unsupported conventions early
        self.model = model
        self.bbox_convention: BBoxConvention = bbox_convention
        self.max_new_tokens = max_new_tokens
        self._client = OpenAI(
            base_url=base_url,
            api_key=os.environ[api_key_env] if api_key_env else "local",
            max_retries=0,
            timeout=timeout_seconds,
        )

    def _generate(self, system: str, image: Image.Image, text: str, max_new_tokens: int) -> str:
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": img_to_data_url(image)}},
                        {"type": "text", "text": text},
                    ],
                },
            ],
            max_tokens=max_new_tokens,
            temperature=0,
        )
        return (response.choices[0].message.content or "").strip()

    def detect_roi(
        self,
        image: str | Image.Image,
        prompt: str,
        extra_images: list[str | Image.Image] | None = None,
    ) -> ROIResult:
        if extra_images:
            raise ValueError("OpenAICompatibleVLM grounds on a single image")
        img = Image.open(image) if isinstance(image, str) else image
        raw = self._generate(
            GROUNDING_SYSTEM, img, GROUNDING_TEXT.format(prompt=prompt), self.max_new_tokens
        )
        parsed = parse_bounding_box_json(raw)
        x1, y1, x2, y2 = parsed[0]["bbox_2d"]
        bbox: BBox = box_to_pixels(img, (x1, y1, x2, y2), self.bbox_convention)
        return ROIResult(crop=crop_roi(img, bbox), bbox=bbox, label=parsed[0].get("label", ""))

    def answer(self, image: str | Image.Image, question: str, system: str, max_new_tokens: int) -> str:
        img = Image.open(image) if isinstance(image, str) else image
        return self._generate(system, img, question, max_new_tokens)
