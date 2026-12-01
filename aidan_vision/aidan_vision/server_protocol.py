"""Pure protocol guards shared by the local answer-model server and tests."""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

# Gemma-4 thought-channel delimiters; any of these in user-visible content is leakage.
THOUGHT_MARKERS = ("<|channel>", "<channel|>", "<|think|>")


def has_thought_marker(text: str | None) -> bool:
    return text is not None and any(marker in text for marker in THOUGHT_MARKERS)


def enforce_serial_tool_calls(
    tool_calls: list[dict] | None,
    parallel_tool_calls: bool | None,
) -> list[dict] | None:
    if parallel_tool_calls is False and tool_calls:
        return tool_calls[:1]
    return tool_calls


# Qwen3.5-family formats (qwen_server.py): thinking ends at </think>; tool calls are XML.
QWEN_THINK_END = "</think>"
QWEN_IM_END = "<|im_end|>"
_TOOL_CALL = re.compile(r"<tool_call>\s*<function=([^>\s]+)>(.*?)</function>\s*</tool_call>", re.DOTALL)
_PARAMETER = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.DOTALL)


def _parameter_value(raw: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def parse_qwen_output(text: str) -> tuple[str | None, str | None, list[dict] | None]:
    """(reasoning, content, tool calls) from text generated after the template's `<think>\\n`.

    Without `</think>` the output never left the thought channel, so it is all reasoning.
    """
    if QWEN_THINK_END not in text:
        return text.strip() or None, None, None
    reasoning, answer = text.split(QWEN_THINK_END, 1)
    calls = [
        {
            "id": f"call_{uuid.uuid4().hex[:8]}",
            "type": "function",
            "function": {
                "name": name,
                "arguments": json.dumps({k: _parameter_value(v) for k, v in _PARAMETER.findall(body)}),
            },
        }
        for name, body in _TOOL_CALL.findall(answer)
    ]
    content = _TOOL_CALL.sub("", answer).replace(QWEN_IM_END, "").strip() or None
    return reasoning.strip() or None, content, calls or None
