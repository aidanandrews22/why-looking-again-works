"""OpenAI-compatible /v1/chat/completions server for Qwen3.8-27B via ExLlamaV3 (Study 2 planner).

A fork of gemma_server.py for Qwen's formats: thinking arrives before `</think>` and is returned as
`reasoning_content`; tool calls are Qwen XML (`<tool_call><function=…><parameter=…>`). The request
audit, serial-tool policy, greedy default and sampled self-consistency match gemma_server.py.

Locked here and reported in every response audit: the per-image pixel cap (`QWEN_MAX_PIXELS`), the
context length (`QWEN_MAX_SEQ_LEN`) and `preserve_thinking=False`. A request's `reasoning_effort`
(low, medium, xhigh) goes to the chat template.

Runs in conda env `qwen38` (ExLlamaV3 1.6.6), from this directory:
    QWEN_MAX_SEQ_LEN=32768 python qwen_server.py --port 1235 --audit-dir <run>/request_audit
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import itertools
import json
import logging
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import uvicorn
from exllamav3 import Cache, Config, Model, Tokenizer
from exllamav3.generator import Generator
from exllamav3.generator.sampler.presets import ArgmaxSampler, CategoricalSampler
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from huggingface_hub import snapshot_download
from PIL import Image
from pydantic import BaseModel

from aidan_vision.request_audit import RUN_TAG_HEADER, RequestAuditWriter
from aidan_vision.server_protocol import (
    QWEN_IM_END,
    QWEN_THINK_END,
    enforce_serial_tool_calls,
    parse_qwen_output,
)

log = logging.getLogger("qwen-server")

MODEL_NAME = "qwen3.8-27b"
MODEL_ID = "turboderp/Qwen3.8-27B-exl3"
MODEL_REVISION = "a35e75a73baee51da709329d19294245cbeeb5d8"  # branch 5.00bpw, 2026-11-05
MAX_SEQ_LEN = int(os.environ.get("QWEN_MAX_SEQ_LEN", "32768"))
MAX_PIXELS = int(os.environ.get("QWEN_MAX_PIXELS", str(2048 * 2048)))
PRESERVE_THINKING = False

model_dir = snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_files_only=True)
config = Config.from_directory(model_dir)
config.vision_pp.max_pixels = MAX_PIXELS  # the checkpoint default is 16,777,216

text_model = Model.from_config(config, component="text")
vision_model = Model.from_config(config, component="vision")
vision_model.load()
cache = Cache(text_model, max_num_tokens=MAX_SEQ_LEN)
text_model.load()
tokenizer = Tokenizer.from_config(config)
generator = Generator(model=text_model, cache=cache, tokenizer=tokenizer)
STOP_CONDITIONS: list[int | str] = [tokenizer.eos_token_id, QWEN_IM_END]


def _image(url: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB")


def _process_messages(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list]:
    """Flatten content lists to text with each image's embedding alias in place."""
    embeddings: list = []
    cleaned: list[dict[str, Any]] = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            parts = []
            for part in content:
                if part.get("type") == "image_url":
                    embedding = vision_model.get_image_embeddings(tokenizer, _image(part["image_url"]["url"]))
                    embeddings.append(embedding)
                    parts.append(embedding.text_alias)
                else:
                    parts.append(part.get("text", ""))
            content = "".join(parts)
        cleaned_message: dict[str, Any] = {"role": message["role"], "content": content or ""}
        if message.get("tool_calls"):
            # The template iterates `arguments|items`, so arguments must be a mapping.
            cleaned_message["tool_calls"] = [
                {"type": "function", "function": {"name": c["function"]["name"], "arguments": json.loads(c["function"]["arguments"])}}
                for c in message["tool_calls"]
            ]
        cleaned.append(cleaned_message)
    return cleaned, embeddings


app = FastAPI(title="Qwen3.8 Server")
_executor = ThreadPoolExecutor(max_workers=1)
_audit_writer: RequestAuditWriter | None = None
_request_ids = itertools.count(1)


class ChatRequest(BaseModel):
    model: str = MODEL_NAME
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    # None or 0 keeps greedy decoding; a positive temperature samples (Study 2 self-consistency).
    temperature: float | None = None
    seed: int | None = None
    max_tokens: int | None = None
    parallel_tool_calls: bool | None = None
    reasoning_effort: str | None = None
    enable_thinking: bool | None = True
    model_config = {"extra": "allow"}


def _generate_sync(req: ChatRequest) -> tuple[dict, dict]:
    """Return the chat completion and the server-side facts persisted to the response audit."""
    messages, embeddings = _process_messages(req.messages)
    template_kwargs: dict[str, Any] = {"preserve_thinking": PRESERVE_THINKING, "enable_thinking": req.enable_thinking}
    if req.tools:
        template_kwargs["tools"] = req.tools
    if req.reasoning_effort is not None:
        template_kwargs["reasoning_effort"] = req.reasoning_effort
    prompt = tokenizer.hf_render_chat_template(messages, add_generation_prompt=True, **template_kwargs)

    sampled = bool(req.temperature)
    output, last = generator.generate(
        prompt=prompt,
        embeddings=embeddings or None,
        max_new_tokens=req.max_tokens,
        sampler=CategoricalSampler(temperature=req.temperature) if sampled else ArgmaxSampler(),
        seed=req.seed if sampled else None,
        encode_special_tokens=True,
        add_bos=False,
        completion_only=True,
        stop_conditions=STOP_CONDITIONS,
        stop_on_loop=(256, 8),
        return_last_results=True,
    )
    reasoning, content, tool_calls = parse_qwen_output(output)
    parsed_tool_call_count = len(tool_calls or [])
    tool_calls = enforce_serial_tool_calls(tool_calls, req.parallel_tool_calls)

    message: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    if tool_calls:
        message["tool_calls"] = tool_calls
    eos_reason = last.get("eos_reason")
    finish_reason = "tool_calls" if tool_calls else "stop"
    if not tool_calls and (eos_reason in ("max_new_tokens", "loop_detected") or QWEN_THINK_END not in output):
        finish_reason = "length"
    usage = {"prompt_tokens": last.get("prompt_tokens", 0), "completion_tokens": last.get("new_tokens", 0)}
    outcome = {
        "parsed_tool_call_count": parsed_tool_call_count,
        "returned_tool_call_count": len(tool_calls or []),
        "finish_reason": finish_reason,
        "eos_reason": eos_reason,
        "content_has_thought_marker": content is not None and ("<think>" in content or QWEN_THINK_END in content),
        "sampler": "categorical" if sampled else "argmax",
        "max_seq_len": MAX_SEQ_LEN,
        "max_pixels": MAX_PIXELS,
        "preserve_thinking": PRESERVE_THINKING,
        "image_sizes": [[e.metadata["original_size"], e.metadata["preprocessed_size"]] for e in embeddings],
        "usage": usage,
    }
    completion = {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": {**usage, "total_tokens": usage["prompt_tokens"] + usage["completion_tokens"]},
    }
    return completion, outcome


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatRequest, request: Request):
    request_id = next(_request_ids)
    run_tag = request.headers.get(RUN_TAG_HEADER, "untagged")
    if _audit_writer is not None:
        _audit_writer.write(request_id, run_tag, req.model_dump(exclude_none=True))
    result, outcome = await asyncio.get_running_loop().run_in_executor(_executor, _generate_sync, req)
    if _audit_writer is not None:
        _audit_writer.write_response(request_id, run_tag, outcome)
    return JSONResponse(content=result)


@app.get("/v1/models")
async def list_models():
    return {"data": [{"id": MODEL_NAME, "object": "model"}]}


def main() -> None:
    global _audit_writer

    parser = argparse.ArgumentParser(description="Qwen3.8-27B OpenAI-compatible server")
    parser.add_argument("--port", type=int, default=1235)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--audit-dir", type=Path)
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args()
    if args.audit_dir is not None:
        _audit_writer = RequestAuditWriter(args.audit_dir)
    logging.basicConfig(level=getattr(logging, args.log_level.upper()))
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
