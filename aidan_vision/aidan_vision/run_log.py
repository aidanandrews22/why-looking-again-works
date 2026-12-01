"""Structured run logging for evaluation and benchmarking."""

from __future__ import annotations

import json
import base64
import shutil
from pathlib import Path

from agents.items import (
    ReasoningItem, ToolCallItem, ToolCallOutputItem, MessageOutputItem, ItemHelpers,
)
from agents.tool import ToolOutputText, ToolOutputImage


def _function_tool_output_sequence(item: ToolCallOutputItem) -> list:
    """Normalize tool return value to a list of parts (Pydantic or API-shaped dicts)."""
    raw = item.raw_item
    if isinstance(raw, dict) and raw.get("type") == "function_call_output":
        inner = raw.get("output")
        if isinstance(inner, list):
            return inner
    out = item.output
    return out if isinstance(out, list) else []


def _tool_error_string(item: ToolCallOutputItem) -> str | None:
    """Agents SDK stores failed tool bodies as a plain string on ``function_call_output``."""
    raw = item.raw_item
    if isinstance(raw, dict) and raw.get("type") == "function_call_output":
        o = raw.get("output")
        if isinstance(o, str) and o.strip():
            return o
    out = item.output
    if isinstance(out, str) and out.strip():
        return out
    return None


def save_run(
    run_dir: Path,
    image_path: str,
    question: str,
    ground_truth: str,
    result,
    config_dict: dict | None = None,
    extra_run_fields: dict | None = None,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(image_path, run_dir / "base.png")

    turns: list[dict] = []
    roi_count = 0

    for item in result.new_items:
        if isinstance(item, ReasoningItem):
            text = " ".join(s.text for s in item.raw_item.summary)
            if text:
                turns.append({"type": "reasoning", "text": text})

        elif isinstance(item, ToolCallItem):
            raw = item.raw_item
            try:
                args = json.loads(raw.arguments) if isinstance(raw.arguments, str) else raw.arguments
            except (json.JSONDecodeError, AttributeError):
                args = getattr(raw, "arguments", {})
            turns.append({"type": "tool_call", "name": getattr(raw, "name", ""), "args": args})

        elif isinstance(item, ToolCallOutputItem):
            entry: dict = {"type": "tool_output"}
            for part in _function_tool_output_sequence(item):
                if isinstance(part, ToolOutputText):
                    entry["text"] = part.text
                elif isinstance(part, ToolOutputImage) and part.image_url:
                    roi_count += 1
                    roi_fname = f"roi_{roi_count:02d}.png"
                    _, b64 = part.image_url.split(",", 1)
                    (run_dir / roi_fname).write_bytes(base64.b64decode(b64))
                    entry["roi_file"] = roi_fname
                elif isinstance(part, dict):
                    ptype = part.get("type")
                    if ptype in ("text", "input_text"):
                        t = part.get("text")
                        if isinstance(t, str) and t:
                            entry["text"] = t
                    elif ptype in ("image", "input_image"):
                        url = part.get("image_url")
                        if isinstance(url, str) and url.startswith("data:") and "," in url:
                            roi_count += 1
                            roi_fname = f"roi_{roi_count:02d}.png"
                            _, b64 = url.split(",", 1)
                            (run_dir / roi_fname).write_bytes(base64.b64decode(b64))
                            entry["roi_file"] = roi_fname
            err = _tool_error_string(item)
            if err:
                entry["tool_error"] = err
            turns.append(entry)

        elif isinstance(item, MessageOutputItem):
            text = ItemHelpers.text_message_output(item)
            if text:
                turns.append({"type": "message", "text": text})

    run_data = {
        "question": question,
        "ground_truth": ground_truth,
        "answer": result.final_output,
        "turns": turns,
    }
    if config_dict:
        run_data["config"] = config_dict
    if extra_run_fields:
        run_data.update(extra_run_fields)

    (run_dir / "run.json").write_text(json.dumps(run_data, indent=2))
