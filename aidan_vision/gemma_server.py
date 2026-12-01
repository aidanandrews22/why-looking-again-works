"""OpenAI-compatible /v1/chat/completions server backed by local Gemma-4 via exllamav3.

Runs in conda env `gemma` (ExLlamaV3; needs pydantic==2.11.0). Agent client may use a different env (e.g. `argus`).
The agents SDK hits this at http://localhost:1234/v1 via:
    OASConfig(agent_model="gemma-4-31b-it", agent_base_url="http://localhost:1234/v1")

Run:
    python gemma_server.py              # default port 1234
    python gemma_server.py --port 9000

Chat request may include ``enable_thinking: true`` — forwarded to the HF chat
template (same as ``processor.apply_chat_template(..., enable_thinking=True)``):
injects ``<|think|>`` at the start of the first system turn and omits the empty
``<|channel>thought`` opener after ``<|turn>model`` so the model can emit
thinking in the intended format (no extra ``model.generate()`` code path).
"""

from __future__ import annotations

import io
import re
import ast
import json
import time
import uuid
import base64
import asyncio
import argparse
import itertools
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from PIL import Image
from pydantic import BaseModel
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import uvicorn

from huggingface_hub import snapshot_download
from exllamav3 import Config, Model, Cache, Tokenizer
from exllamav3.cache import CacheLayer_quant
from exllamav3.generator import Generator
from exllamav3.generator.sampler.presets import ArgmaxSampler, CategoricalSampler

from aidan_vision.model_lock import (
    AGENT_MAX_TOKENS,
    AGENT_MODEL_NAME,
    AGENT_REPOSITORY,
    AGENT_REVISION,
)
from aidan_vision.request_audit import RequestAuditWriter, RUN_TAG_HEADER
from aidan_vision.server_protocol import enforce_serial_tool_calls, has_thought_marker

log = logging.getLogger("gemma-server")

# ── Model loading (exact original config — do not alter) ─────────────────────

MODEL_ID = AGENT_REPOSITORY
MODEL_REVISION = AGENT_REVISION
# Study 1 ran at 10240; Study 2 sets GEMMA_MAX_SEQ_LEN=16384 for its 8192-token answer cap.
MAX_SEQ_LEN = int(os.environ.get("GEMMA_MAX_SEQ_LEN", "10240"))

model_dir = snapshot_download(
    MODEL_ID,
    revision=MODEL_REVISION,
    local_files_only=True,
)
config = Config.from_directory(model_dir)

# https://huggingface.co/turboderp/gemma-4-26B-A4B-it-exl3/tree/5.10bpw
# https://huggingface.co/turboderp/gemma-4-31b-it-exl3/tree/5.00bpw

text_model = Model.from_config(config, component="text")
vision_model = Model.from_config(config, component="vision")

vision_model.load()
cache = Cache(text_model, max_num_tokens=MAX_SEQ_LEN, layer_type=CacheLayer_quant, k_bits=6, v_bits=6)
text_model.load()

tokenizer = Tokenizer.from_config(config)
generator = Generator(model=text_model, cache=cache, tokenizer=tokenizer)
sampler = ArgmaxSampler()


# Gemma-4 Jinja chat template ends every turn with this marker (see tokenizer `eot_token`).
# The model often reaches `<turn|>` without ever sampling the true `<eos>` token, so ExLlama
# would otherwise run until max_new_tokens.
GEMMA_TURN_END = "<turn|>"


def _default_stop_conditions() -> list[int | str]:
    """Stop on canonical `<eos>` (HF eos_token_id) and on Gemma end-of-turn.

    We intentionally do not pass the full `config.eos_token_id_list`: extra ids can fire at
    inner segment boundaries and truncate thought/content. String stop `<turn|>` matches the
    template’s assistant turn terminator.
    """
    cond: list[int | str] = []
    eid = tokenizer.eos_token_id
    if isinstance(eid, int):
        cond.append(eid)
    cond.append(GEMMA_TURN_END)
    return cond


DEFAULT_STOP_CONDITIONS = _default_stop_conditions()

# Default cap: long answers + thought-channel traces need more than 1024 new tokens.
DEFAULT_MAX_TOKENS = AGENT_MAX_TOKENS

# ── Helpers ──────────────────────────────────────────────────────────────────

def _decode_data_url(data_url: str) -> Image.Image:
    _, b64 = data_url.split(",", 1)
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")


def _process_messages(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list]:
    """Walk messages, pull out images → vision embeddings, flatten content arrays."""
    embeddings: list = []
    cleaned: list[dict[str, Any]] = []

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content")

        if isinstance(content, list):
            text_parts: list[str] = []
            for part in content:
                if not isinstance(part, dict):
                    text_parts.append(str(part))
                    continue
                ptype = part.get("type", "")
                if ptype in ("image_url", "input_image"):
                    url = part.get("image_url", part.get("url", ""))
                    if isinstance(url, dict):
                        url = url.get("url", "")
                    if url.startswith("data:"):
                        pil = _decode_data_url(url)
                        mme = vision_model.get_image_embeddings(tokenizer, pil)
                        embeddings.append(mme)
                        text_parts.append(mme.text_alias)
                elif ptype in ("text", "input_text"):
                    text_parts.append(part.get("text", ""))
            cleaned.append({"role": role, "content": "\n".join(text_parts)})

        elif role == "assistant" and msg.get("tool_calls"):
            tc = msg["tool_calls"]
            cleaned.append({"role": "assistant", "tool_calls": [
                {"type": "function", "function": {
                    "name": c["function"]["name"],
                    "arguments": (
                        json.loads(c["function"]["arguments"])
                        if isinstance(c["function"]["arguments"], str)
                        else c["function"]["arguments"]
                    ),
                }} for c in tc
            ]})

        elif role == "tool":
            cleaned.append(msg)

        elif content is not None:
            cleaned.append({"role": role, "content": str(content)})
        else:
            cleaned.append(msg)

    return cleaned, embeddings


_TC_JSON = re.compile(r"```tool_code\s*\n(.+?)\n\s*```", re.DOTALL)
_TC_TAG = re.compile(r"<\|?tool_call\|?>(.+?)<\|?/?tool_call\|?>", re.DOTALL)
# Opening tag for the thought stream (after <|turn>model when enable_thinking omits empty <channel|>).
_THOUGHT_OPEN = re.compile(r"<\|channel>thought\s*", re.IGNORECASE)
# Closing delimiter before user-facing / next segment (matches Gemma decoded output, not <|channel>).
_THOUGHT_CLOSE = re.compile(r"<channel\|>", re.IGNORECASE)


def _gemma_thought_reasoning(text: str) -> str | None:
    """Extract text inside <|channel>thought … <channel|> blocks.

    With ``enable_thinking=True`` the template does not insert an empty
    ``<|channel>thought\\n<channel|>`` right after ``<|turn>model``; the model
    opens thought and writes prose, then closes with ``<channel|>``. A regex
    that assumed ``thought\\n<channel|>`` immediately before the body never
    matched, so reasoning was dropped while ``_GEMMA_NOISE`` still stripped
    the block from ``content``.
    """
    parts: list[str] = []
    for m in _THOUGHT_OPEN.finditer(text):
        pos = m.end()
        rest = text[pos:]
        rest_stripped = rest.lstrip("\n\r \t")
        pos += len(rest) - len(rest_stripped)
        if rest_stripped.startswith("<channel|>"):
            continue
        close_m = _THOUGHT_CLOSE.search(text, pos)
        if close_m is None:
            body = text[pos:].strip()
            if body:
                parts.append(body)
            continue
        body = text[pos:close_m.start()].strip()
        if body:
            parts.append(body)
    if not parts:
        return None
    dedup: list[str] = []
    for p in parts:
        if not dedup or dedup[-1] != p:
            dedup.append(p)
    return "\n\n".join(dedup)


_GEMMA_NOISE = re.compile(
    r"<\|channel>.*?<channel\|>"
    r"|<\|tool_response>.*?(?=<\||$)"
    r"|<turn\|>"
    r"|<eos>",
    re.DOTALL,
)


def _parse_tool_calls(text: str) -> tuple[str | None, list[dict] | None]:
    """Extract structured tool calls from Gemma output, return (content, tool_calls)."""
    calls: list[dict] = []

    for m in _TC_JSON.finditer(text):
        raw = m.group(1).strip()
        parsed = _parse_function_call(raw)
        if parsed:
            calls.append(parsed)

    if not calls:
        for m in _TC_TAG.finditer(text):
            raw = m.group(1).strip()
            if raw.startswith("call:"):
                raw = raw[5:]
            parsed = _parse_function_call(raw)
            if parsed:
                calls.append(parsed)

    if not calls:
        clean = _GEMMA_NOISE.sub("", text).strip() or None
        return clean, None

    clean = _TC_JSON.sub("", text)
    clean = _TC_TAG.sub("", clean)
    clean = _GEMMA_NOISE.sub("", clean).strip() or None
    return clean, calls


def _normalize_gemma_tokens(s: str) -> str:
    """Replace Gemma-4 decoded special tokens with their plain equivalents."""
    return s.replace('<|"|>', '"').replace("<|'|>", "'")


def _parse_function_call(raw: str) -> dict | None:
    """Parse 'func(a=v,...)', 'func{k:v,...}', or JSON into an OpenAI tool_call dict."""
    raw = _normalize_gemma_tokens(raw)

    # Try JSON first
    try:
        obj = json.loads(raw)
        if "name" in obj:
            return _tc("call", obj["name"], json.dumps(obj.get("arguments", {})))
    except (json.JSONDecodeError, TypeError):
        pass

    # func_name(kwarg=val, ...) or func_name{key:val, ...}
    match = re.match(r"(\w+)\s*([(\{])(.+?)[)\}]\s*$", raw, re.DOTALL)
    if not match:
        match = re.match(r"(\w+)\s*[(\{]\s*[)\}]\s*$", raw)
        if match:
            return _tc("call", match.group(1), "{}")
        return None

    name, bracket, args_str = match.group(1), match.group(2), match.group(3)

    # Brace syntax {key:val} → try JSON parse
    if bracket == "{":
        try:
            args = json.loads(f"{{{args_str}}}")
            return _tc("call", name, json.dumps(args))
        except json.JSONDecodeError:
            pass
        # Brace with unquoted keys: {prompt:"x"} → add quotes around keys
        try:
            fixed = re.sub(r'(\w+)\s*:', r'"\1":', args_str)
            args = json.loads(f"{{{fixed}}}")
            return _tc("call", name, json.dumps(args))
        except json.JSONDecodeError:
            pass

    # Paren syntax (kwarg=val, ...) → ast.literal_eval
    try:
        args = dict(ast.literal_eval(f"dict({args_str})"))
        return _tc("call", name, json.dumps(args))
    except Exception:
        pass

    # Last resort: try wrapping as JSON
    try:
        args = json.loads(f"{{{args_str}}}")
        return _tc("call", name, json.dumps(args))
    except Exception:
        pass

    return None


def _tc(prefix: str, name: str, arguments: str) -> dict:
    return {
        "id": f"{prefix}_{uuid.uuid4().hex[:8]}",
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


# ── Server ───────────────────────────────────────────────────────────────────

app = FastAPI(title="Gemma-4 Server")
_executor = ThreadPoolExecutor(max_workers=1)
_audit_writer: RequestAuditWriter | None = None
_request_ids = itertools.count(1)


class ChatRequest(BaseModel):
    model: str = AGENT_MODEL_NAME
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    # None or 0 keeps greedy decoding; a positive temperature samples (Study 2 self-consistency).
    temperature: float | None = None
    seed: int | None = None
    max_tokens: int | None = None
    parallel_tool_calls: bool | None = None
    # Gemma-4 Jinja only; omit or null → default (empty thought channel after <|turn>model).
    enable_thinking: bool | None = True
    model_config = {"extra": "allow"}


def _generate_sync(req: ChatRequest) -> tuple[dict, dict]:
    """Return the chat completion and the server-side facts persisted to the response audit."""
    messages, embeddings = _process_messages(req.messages)
    max_tokens = req.max_tokens if req.max_tokens is not None else DEFAULT_MAX_TOKENS

    template_kwargs: dict[str, Any] = {"add_generation_prompt": True}
    if req.tools:
        template_kwargs["tools"] = req.tools
    if req.enable_thinking is not None:
        template_kwargs["enable_thinking"] = req.enable_thinking

    try:
        prompt = tokenizer.hf_render_chat_template(messages, **template_kwargs)
    except (TypeError, Exception) as e:
        log.warning("Chat template with tools failed (%s), falling back to text injection", e)
        if req.tools:
            tool_block = _format_tools_as_text(req.tools)
            if messages and messages[0].get("role") == "system":
                messages[0]["content"] += "\n\n" + tool_block
            else:
                messages.insert(0, {"role": "system", "content": tool_block})
        fb_kw: dict[str, Any] = {"add_generation_prompt": True}
        if req.enable_thinking is not None:
            fb_kw["enable_thinking"] = req.enable_thinking
        prompt = tokenizer.hf_render_chat_template(messages, **fb_kw)

    log.debug("Prompt length: %d chars, %d embeddings", len(prompt), len(embeddings))

    sampled = bool(req.temperature)
    output, last = generator.generate(
        prompt=prompt,
        embeddings=embeddings if embeddings else None,
        max_new_tokens=max_tokens,
        sampler=CategoricalSampler(temperature=req.temperature) if sampled else sampler,
        seed=req.seed if sampled else None,
        encode_special_tokens=True,
        add_bos=False,
        completion_only=True,
        stop_conditions=DEFAULT_STOP_CONDITIONS,
        stop_on_loop=(256, 8),
        return_last_results=True,
    )

    log.debug("Raw output: %s", output[:500])
    if last:
        log.debug("eos_reason: %s", last.get("eos_reason"))

    reasoning_text = _gemma_thought_reasoning(output)
    content, tool_calls = _parse_tool_calls(output)
    parsed_tool_call_count = len(tool_calls) if tool_calls else 0
    tool_calls = enforce_serial_tool_calls(tool_calls, req.parallel_tool_calls)
    if tool_calls and len(tool_calls) != parsed_tool_call_count:
        log.warning(
            "Serial tool policy kept 1 of %d model-emitted tool calls",
            parsed_tool_call_count,
        )

    message: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning_text is not None:
        # OpenAI Python + agents SDK: ChatCmplConverter.message_to_output_items only
        # promotes hasattr(message, "reasoning_content") into ReasoningItem — not "reasoning".
        message["reasoning"] = reasoning_text
        message["reasoning_content"] = reasoning_text
    if tool_calls:
        message["tool_calls"] = tool_calls

    finish_reason = "tool_calls" if tool_calls else "stop"
    eos_reason = last.get("eos_reason") if last else None
    if not tool_calls and eos_reason in ("max_new_tokens", "loop_detected"):
        finish_reason = "length"

    outcome = {
        "parsed_tool_call_count": parsed_tool_call_count,
        "returned_tool_call_count": len(tool_calls) if tool_calls else 0,
        "finish_reason": finish_reason,
        "eos_reason": eos_reason,
        "content_has_thought_marker": has_thought_marker(content),
        "sampler": "categorical" if sampled else "argmax",
        "max_seq_len": MAX_SEQ_LEN,
    }
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish_reason,
        }],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }, outcome


def _format_tools_as_text(tools: list[dict]) -> str:
    """Fallback: render tool definitions as plain text for the system prompt."""
    lines = [
        "You have access to tools. To call one, respond ONLY with a tool_code block:\n",
        "```tool_code",
        "function_name(arg1=\"value1\", arg2=123)",
        "```\n",
        "Available tools:",
    ]
    for t in tools:
        fn = t.get("function", t)
        name = fn.get("name", "?")
        desc = fn.get("description", "")
        params = fn.get("parameters", {}).get("properties", {})
        param_strs = [f"{k}: {v.get('type', 'any')}" for k, v in params.items()]
        lines.append(f"- {name}({', '.join(param_strs)}): {desc}")
    return "\n".join(lines)


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatRequest, request: Request):
    request_id = next(_request_ids)
    run_tag = request.headers.get(RUN_TAG_HEADER, "untagged")
    if _audit_writer is not None:
        _audit_writer.write(request_id, run_tag, req.model_dump(exclude_none=True))
    loop = asyncio.get_event_loop()
    result, outcome = await loop.run_in_executor(_executor, _generate_sync, req)
    if _audit_writer is not None:
        _audit_writer.write_response(request_id, run_tag, outcome)
    return JSONResponse(content=result)


@app.get("/v1/models")
async def list_models():
    return {"data": [{"id": AGENT_MODEL_NAME, "object": "model"}]}


def main():
    global _audit_writer

    p = argparse.ArgumentParser(description="Gemma-4 OpenAI-compatible server")
    p.add_argument("--port", type=int, default=1234)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--audit-dir", type=Path)
    p.add_argument("--log-level", default="info")
    args = p.parse_args()
    if args.audit_dir is not None:
        _audit_writer = RequestAuditWriter(args.audit_dir)
    logging.basicConfig(level=getattr(logging, args.log_level.upper()))
    print(f"Gemma-4 server starting on {args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    print("Starting Gemma-4 server...")
    main()
