#!/usr/bin/env python3
"""Probe the local Gemma OpenAI-compatible server (gemma_server.py) for diagnosis.

Does not import exllamav3 — only HTTP. Run with the server already up, e.g.:
    python gemma_server.py
    python query_gemma.py --text "Say hello in one sentence."
    python query_gemma.py --image ./some.png --text "What is in this image?"

Reasoning vs aidan_vision agent:
  - Gemma-4 writes optional ``<|channel>thought`` … ``<channel|>`` blocks in the raw
    completion. The server may echo extracted thought text in ``message.reasoning``
    and ``message.reasoning_content``.
  - The OpenAI Agents SDK (``agents.models.chatcmpl_converter``) only turns
    ``message.reasoning_content`` into a ``ReasoningItem`` for run logs — not the
    key ``reasoning`` alone. So ``python -m aidan_vision`` can show separate
    ``turns[].type == "reasoning"`` when the server sets ``reasoning_content``.
  - Plain chat (no tool template) often omits repeated channel headers; then the
    whole answer is normal prose in ``content`` only — that is still "thought
    channel" text in the template, just without delimiter tokens in the string.

Tool calls (same path as ``python -m aidan_vision``):
  - The agent sends ``tools=[...]`` on each chat completion; ``gemma_server``
    passes that into ``hf_render_chat_template(..., tools=...)`` so Gemma emits
    declarations + ``<|tool_call>`` / `` ```tool_code`` blocks.
  - The server parses those into OpenAI-shaped ``message.tool_calls`` and strips
    them from ``content``; ``finish_reason`` becomes ``tool_calls``.
  - The Agents SDK maps ``message.tool_calls`` to ``ToolCallItem`` via
    ``chatcmpl_converter.message_to_output_items`` (after optional
    ``reasoning_content`` → ``ReasoningItem``).
  - Use ``--tools path.json`` here to POST a tool list and reproduce that path
    without the full agent.
  - ``--enable-thinking`` sends ``enable_thinking: true`` (Gemma-4 Jinja; same idea
    as ``processor.apply_chat_template(..., enable_thinking=True)`` in ``test.py``).
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import sys
from pathlib import Path

import requests


def _image_data_url(path: str) -> str:
    raw = Path(path).read_bytes()
    b64 = base64.standard_b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _build_messages(text: str, image_path: str | None) -> list[dict]:
    if not image_path:
        return [{"role": "user", "content": text}]
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": text},
                {"type": "image_url", "image_url": {"url": _image_data_url(image_path)}},
            ],
        }
    ]


def _repeat_hint(s: str, chunk: int = 80) -> str:
    """Cheap heuristic: if a short tail substring appears many times, flag it."""
    if len(s) < chunk * 3:
        return "(too short for repeat heuristic)"
    tail = s[-chunk:]
    n = len(re.findall(re.escape(tail), s))
    return f"last-{chunk}-char substring count in full string: {n}"


def main() -> None:
    p = argparse.ArgumentParser(description="POST /v1/chat/completions to local Gemma server")
    p.add_argument("--base-url", default="http://127.0.0.1:1234/v1", help="OpenAI-compatible base URL")
    p.add_argument("--model", default="gemma-4-31b-it")
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--text", default="Reply in one short sentence.", help="User message text")
    p.add_argument("--image", default=None, help="Optional image path (PNG/JPEG as data URL)")
    p.add_argument("--dump-response", action="store_true", help="Print full JSON response")
    p.add_argument("--dump-content", action="store_true", help="Print full assistant content (no truncation)")
    p.add_argument(
        "--tools",
        metavar="FILE",
        default=None,
        help="JSON file: OpenAI-style tools list [{type,function:{name,description,parameters}}, ...]",
    )
    p.add_argument(
        "--enable-thinking",
        default=True,
        action="store_true",
        help="POST enable_thinking: true (Gemma-4 chat template; matches HF processor)",
    )
    args = p.parse_args()

    url = args.base_url.rstrip("/") + "/chat/completions"
    body: dict = {
        "model": args.model,
        "messages": _build_messages(args.text, args.image),
        "max_tokens": args.max_tokens,
    }
    if args.tools:
        body["tools"] = json.loads(Path(args.tools).read_text())
    if args.enable_thinking:
        body["enable_thinking"] = True

    r = requests.post(url, json=body, timeout=600)
    print(f"HTTP {r.status_code}  {url}")
    if r.status_code != 200:
        print(r.text)
        sys.exit(1)

    data = r.json()
    if args.dump_response:
        print(json.dumps(data, indent=2))
        msg = data.get("choices", [{}])[0].get("message", {})
        rc = msg.get("reasoning_content")
        if rc:
            print(f"\n# message.reasoning_content present ({len(rc)} chars); also in message.reasoning")
        elif msg.get("reasoning"):
            print(f"\n# message.reasoning present ({len(msg['reasoning'])} chars)")
        return

    choice = data.get("choices", [{}])[0]
    msg = choice.get("message", {})
    content = msg.get("content")
    tool_calls = msg.get("tool_calls")
    reasoning = msg.get("reasoning")
    reasoning_content = msg.get("reasoning_content")

    print("finish_reason:", choice.get("finish_reason"))
    if reasoning is not None:
        print("message.reasoning length:", len(reasoning))
    if reasoning_content is not None:
        print("message.reasoning_content length:", len(reasoning_content))
    elif reasoning is None:
        print("(no message.reasoning / reasoning_content — see module docstring)")
    print("content type:", type(content).__name__)
    if content is None:
        print("content: None")
    elif isinstance(content, str):
        print("content length (chars):", len(content))
        print("content length (lines):", content.count("\n") + 1)
        print(_repeat_hint(content))
        # Show head / tail for quick eyeball without --dump-content
        head, tail = content[:400], content[-400:]
        print("\n--- content head (400 chars) ---\n", head, sep="")
        print("\n--- content tail (400 chars) ---\n", tail, sep="")
        if args.dump_content:
            print("\n--- full content ---\n", content, sep="")
            if reasoning_content:
                print("\n--- reasoning_content (full) ---\n", reasoning_content, sep="")
            if reasoning:
                print("\n--- reasoning (full) ---\n", reasoning, sep="")
    else:
        print("content:", json.dumps(content, indent=2)[:2000])

    if tool_calls:
        print("\ntool_calls:", len(tool_calls))
        for tc in tool_calls[:10]:
            fn = tc.get("function", {})
            print(" ", tc.get("id", ""), fn.get("name"), repr(fn.get("arguments", "")[:300]))
    else:
        print("\ntool_calls: (none)")

    usage = data.get("usage", {})
    if usage:
        print("\nusage (from server):", usage)


if __name__ == "__main__":
    main()
