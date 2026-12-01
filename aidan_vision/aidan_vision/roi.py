"""Shared ROI processing: image encoding, bounding box parsing, geometry, cropping."""

from __future__ import annotations

import io
import re
import json
import base64
from PIL import Image

BBox = tuple[int, int, int, int]


def encode_image_b64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def img_to_data_url(img: str | Image.Image) -> str:
    if isinstance(img, str):
        ext = img.rsplit(".", 1)[-1].lower()
        mime = {
            "jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png",
            "webp": "image/webp", "gif": "image/gif",
        }.get(ext, "image/png")
        return f"data:{mime};base64,{encode_image_b64(img)}"
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}"


def parse_bounding_box_json(text: str) -> list[dict]:
    """Parse Qwen-style bbox JSON; tolerate prose, markdown fences, and thinking tags."""
    text = re.sub(
        r"<think>.*?</think>",
        "",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    text = text.replace("```json", "").replace("```", "").strip()

    def _normalize(data: object) -> list[dict]:
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            return [data]
        raise TypeError("expected list or dict")

    try:
        return _normalize(json.loads(text))
    except (json.JSONDecodeError, TypeError, ValueError):
        pass

    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch not in "{[":
            continue
        try:
            val, _ = decoder.raw_decode(text[i:])
            return _normalize(val)
        except (json.JSONDecodeError, ValueError, TypeError):
            continue

    raise ValueError(f"No valid bbox JSON in model output (prefix): {text[:400]!r}")


def normalize_box_1000(image: Image.Image, bbox: BBox) -> BBox:
    """Scale from 0-1000 coordinate space to pixel coordinates."""
    w, h = image.size
    x1, y1, x2, y2 = bbox
    return (int(x1 / 1000 * w), int(y1 / 1000 * h), int(x2 / 1000 * w), int(y2 / 1000 * h))


def get_padded_roi_bbox(image: Image.Image, bbox: BBox, expand: float = 0.2) -> BBox:
    """Expand bbox with padding, then square-pad to maintain aspect ratio."""
    w, h = image.size
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    x1, y1 = max(0, x1 - int(bw * expand)), max(0, y1 - int(bh * expand))
    x2, y2 = min(w, x2 + int(bw * expand)), min(h, y2 + int(bh * expand))
    side = max(x2 - x1, y2 - y1)
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    x1, y1 = max(0, cx - side // 2), max(0, cy - side // 2)
    x2, y2 = min(w, x1 + side), min(h, y1 + side)
    return (x1, y1, x2, y2)


def crop_roi(image: Image.Image, bbox: BBox) -> Image.Image:
    """Crop, square-pad, and upscale a region of interest."""
    x1, y1, x2, y2 = get_padded_roi_bbox(image, bbox)
    crop = image.crop((x1, y1, x2, y2))
    cw, ch = crop.size
    side = max(cw, ch)
    padded = Image.new("RGB", (side, side), (0, 0, 0))
    padded.paste(crop, ((side - cw) // 2, (side - ch) // 2))
    target = min(image.size)
    if side < target:
        padded = padded.resize((target, target), Image.Resampling.LANCZOS)
    return padded
