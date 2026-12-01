"""OpenAI-compatible ``/v1/chat/completions`` for HF chat models + heavy quant.

Supported families (``--family``; default ``auto`` infers from ``--model``):

- **gemma3** — ``Gemma3ForConditionalGeneration`` (e.g. ``google/gemma-3-27b-it``).
- **qwen3_5** — ``Qwen3_5ForConditionalGeneration`` (e.g. ``Qwen/Qwen3.5-9B``).

BitsAndBytes: ``--quant 4bit`` (default), ``8bit``, or ``none`` (BF16; also use with pre-4bit
hub repos). Large Gemma checkpoints need a lot of VRAM unless quantized on hub.

Examples::

    pip install bitsandbytes accelerate 'transformers>=4.51' fastapi uvicorn pydantic pillow

    python hf_gemma3_chat_server.py --model google/gemma-3-27b-it --quant 4bit --port 1235
    python hf_gemma3_chat_server.py --model Qwen/Qwen3.5-9B --family qwen3_5 --quant 4bit --port 1236

    python -m aidan_vision --agent-model Qwen/Qwen3.5-9B \\
      --agent-base-url http://localhost:1236/v1 --vlm-backend local ...

Gated models may require ``huggingface-cli login`` and license acceptance on the Hub.
"""

from __future__ import annotations

import ast
import asyncio
import argparse
import base64
import io
import json
import logging
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal

import torch
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from PIL import Image
from pydantic import BaseModel
import uvicorn

log = logging.getLogger("hf-chat")

DEFAULT_MODEL_ID = "google/gemma-3-27b-it"
DEFAULT_MAX_TOKENS = 4096

_Backend = Literal["gemma3", "qwen3_5"]
_backend: _Backend = "gemma3"

_TC_JSON = re.compile(r"```tool_code\s*\n(.+?)\n\s*```", re.DOTALL)
_TC_TAG = re.compile(r"<\|?tool_call\|?>(.+?)<\|?/?tool_call\|?>", re.DOTALL)
_THOUGHT_OPEN = re.compile(r"<\|channel>thought\s*", re.IGNORECASE)
_THOUGHT_CLOSE = re.compile(r"<channel\|>", re.IGNORECASE)

_GEMMA_NOISE = re.compile(
    r"<\|channel>.*?<channel\|>"
    r"|<\|tool_response>.*?(?=<\||$)"
    r"|<turn\|>"
    r"|<eos>",
    re.DOTALL,
)

# Qwen3.5 chat / tools (HF template): XML tool blocks + redacted thinking + <|im_start|>… continuations.
_QWEN_TOOL_BLOCK = re.compile(r"<tool_call>\s*([\s\S]*?)\s*</tool_call>", re.IGNORECASE)
_QWEN_FN_EQ = re.compile(r"<function=([a-zA-Z0-9_.-]+)\s*>", re.IGNORECASE)
_QWEN_PARAM = re.compile(
    r"<parameter=([a-zA-Z0-9_]+)\s*>([\s\S]*?)</parameter>",
    re.IGNORECASE,
)
_QWEN_THINK = re.compile(
    r"(?:<think>|<think>)([\s\S]*?)(?:</think>|</think>)",
    re.IGNORECASE,
)


def _truncate_qwen_completion(raw: str) -> str:
    """Drop model-written next turns (user/tool/assistant) after the first assistant segment."""
    im = "<|im_" + "start|>"
    markers = (
        "\n" + im + "user\n",
        "\n" + im + "user",
        im + "user\n",
        im + "user",
        "\n" + im + "assistant\n",
        "\n" + im + "assistant",
        "<tool_response>",
        "\n" + im + "tool\n",
        "\n" + im + "tool",
    )
    cut = len(raw)
    for m in markers:
        j = raw.find(m)
        if j >= 0:
            cut = min(cut, j)
    return raw[:cut].rstrip()


def _parse_qwen_xml_tool_calls(text: str) -> list[dict]:
    calls: list[dict] = []
    for m in _QWEN_TOOL_BLOCK.finditer(text):
        inner = m.group(1).strip()
        fn_m = _QWEN_FN_EQ.search(inner)
        if not fn_m:
            continue
        name = fn_m.group(1).strip()
        args: dict[str, Any] = {}
        for pm in _QWEN_PARAM.finditer(inner):
            key = pm.group(1).strip()
            val = pm.group(2).strip()
            args[key] = val
        calls.append(_tc("call", name, json.dumps(args, ensure_ascii=False)))
    return calls


def _extract_qwen_reasoning(text: str) -> str | None:
    parts: list[str] = []
    for m in _QWEN_THINK.finditer(text):
        body = (m.group(1) or "").strip()
        if body:
            parts.append(body)
    if not parts:
        return None
    out: list[str] = []
    for p in parts:
        if not out or out[-1] != p:
            out.append(p)
    return "\n\n".join(out)


def _strip_qwen_for_assistant_content(text: str) -> str:
    """Remove thinking + tool XML from the assistant string exposed as message.content."""
    s = _QWEN_THINK.sub("", text)
    s = _QWEN_TOOL_BLOCK.sub("", s)
    im_end = "<|" + "redacted_im_end|>"
    s = s.replace(im_end, "")
    eot = "<|" + "endoftext|>"
    s = s.replace(eot, "")
    return s.strip()


def _decode_data_url(data_url: str) -> Image.Image:
    _, b64 = data_url.split(",", 1)
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")


def _normalize_gemma_tokens(s: str) -> str:
    return s.replace('<|"|>', '"').replace("<|'|>", "'")


def _tc(prefix: str, name: str, arguments: str) -> dict:
    return {
        "id": f"{prefix}_{uuid.uuid4().hex[:8]}",
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def _parse_function_call(raw: str) -> dict | None:
    raw = _normalize_gemma_tokens(raw)
    try:
        obj = json.loads(raw)
        if "name" in obj:
            return _tc("call", obj["name"], json.dumps(obj.get("arguments", {})))
    except (json.JSONDecodeError, TypeError):
        pass

    match = re.match(r"(\w+)\s*([(\{])(.+?)[)\}]\s*$", raw, re.DOTALL)
    if not match:
        match = re.match(r"(\w+)\s*[(\{]\s*[)\}]\s*$", raw)
        if match:
            return _tc("call", match.group(1), "{}")
        return None

    name, bracket, args_str = match.group(1), match.group(2), match.group(3)

    if bracket == "{":
        try:
            args = json.loads(f"{{{args_str}}}")
            return _tc("call", name, json.dumps(args))
        except json.JSONDecodeError:
            pass
        try:
            fixed = re.sub(r"(\w+)\s*:", r'"\1":', args_str)
            args = json.loads(f"{{{fixed}}}")
            return _tc("call", name, json.dumps(args))
        except json.JSONDecodeError:
            pass

    try:
        args = dict(ast.literal_eval(f"dict({args_str})"))
        return _tc("call", name, json.dumps(args))
    except Exception:
        pass

    try:
        args = json.loads(f"{{{args_str}}}")
        return _tc("call", name, json.dumps(args))
    except Exception:
        pass

    return None


def _parse_tool_calls(text: str) -> tuple[str | None, list[dict] | None]:
    calls: list[dict] = []
    for m in _TC_JSON.finditer(text):
        parsed = _parse_function_call(m.group(1).strip())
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


def _gemma_thought_reasoning(text: str) -> str | None:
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


def _format_tools_as_text(tools: list[dict]) -> str:
    lines = [
        "You have access to tools. To call one, respond ONLY with a tool_code block:\n",
        "```tool_code",
        'function_name(arg1="value1", arg2=123)',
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


def _openai_messages_to_hf_multimodal(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Map OpenAI-style chat (input_text / input_image) to HF multimodal message layout."""
    out: list[dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content")

        if isinstance(content, list):
            parts: list[dict[str, Any]] = []
            for p in content:
                if not isinstance(p, dict):
                    continue
                ptype = p.get("type", "")
                if ptype in ("text", "input_text"):
                    parts.append({"type": "text", "text": p.get("text", "")})
                elif ptype in ("image_url", "input_image"):
                    url = p.get("image_url", p.get("url", ""))
                    if isinstance(url, dict):
                        url = url.get("url", "")
                    if isinstance(url, str) and url.startswith("data:"):
                        parts.append({"type": "image", "image": _decode_data_url(url)})
                    elif isinstance(url, str) and url:
                        parts.append({"type": "image", "image": url})
                elif ptype == "image":
                    parts.append(p)
            out.append({"role": role, "content": parts})
        elif role == "assistant" and msg.get("tool_calls"):
            out.append({
                "role": "assistant",
                "content": [{"type": "text", "text": json.dumps(msg["tool_calls"])}],
            })
        elif role == "tool":
            out.append(msg)
        else:
            out.append({"role": role, "content": [{"type": "text", "text": str(content or "")}]})
    return out


# Populated in main()
_processor = None
_model = None
_served_model_id: str = DEFAULT_MODEL_ID


def _infer_backend(model_id: str, family: str) -> _Backend:
    fam = (family or "auto").strip().lower()
    if fam == "gemma3":
        return "gemma3"
    if fam in ("qwen3_5", "qwen35", "qwen3.5"):
        return "qwen3_5"
    mid = model_id.lower()
    if "gemma-3" in mid or "/gemma3" in mid:
        return "gemma3"
    if "qwen3.5" in mid or "qwen3_5" in mid:
        return "qwen3_5"
    try:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
        mt = getattr(cfg, "model_type", "") or ""
        if mt in ("gemma3",):
            return "gemma3"
        if mt in ("qwen3_5", "qwen3_5_moe"):
            return "qwen3_5"
    except Exception as e:
        log.warning("Could not infer model family from config (%s); defaulting to gemma3", e)
    return "gemma3"


def _quant_load_kw(quant: str) -> dict[str, Any]:
    from transformers import BitsAndBytesConfig

    load_kw: dict[str, Any] = {"device_map": "auto", "trust_remote_code": True}
    if quant == "4bit":
        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
        )
    elif quant == "8bit":
        load_kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    else:
        load_kw["torch_dtype"] = torch.bfloat16
    return load_kw


def _load_model(model_id: str, quant: str, family: str) -> None:
    global _processor, _model, _served_model_id, _backend
    from transformers import AutoProcessor

    _backend = _infer_backend(model_id, family)
    _served_model_id = model_id
    load_kw = _quant_load_kw(quant)

    log.info("Loading %s backend=%s quant=%s …", model_id, _backend, quant)
    _processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)

    if _backend == "gemma3":
        from transformers import Gemma3ForConditionalGeneration

        _model = Gemma3ForConditionalGeneration.from_pretrained(model_id, **load_kw)
    else:
        from transformers import Qwen3_5ForConditionalGeneration

        _model = Qwen3_5ForConditionalGeneration.from_pretrained(model_id, **load_kw)

    _model.eval()


def _generate_sync(req: ChatRequest) -> dict:
    assert _processor is not None and _model is not None

    hf_messages = _openai_messages_to_hf_multimodal(req.messages)
    max_tokens = req.max_tokens if req.max_tokens is not None else DEFAULT_MAX_TOKENS

    tmpl_kw: dict[str, Any] = {
        "add_generation_prompt": True,
        "tokenize": True,
        "return_dict": True,
        "return_tensors": "pt",
    }
    if req.tools:
        tmpl_kw["tools"] = req.tools
    if req.enable_thinking is not None:
        tmpl_kw["enable_thinking"] = req.enable_thinking

    try:
        inputs = _processor.apply_chat_template(hf_messages, **tmpl_kw)
    except (TypeError, ValueError) as e:
        log.warning("apply_chat_template failed (%s); retrying without tools/thinking kwargs", e)
        if req.tools:
            tool_block = _format_tools_as_text(req.tools)
            if hf_messages and hf_messages[0].get("role") == "system":
                c0 = hf_messages[0]["content"]
                if isinstance(c0, list) and c0 and c0[0].get("type") == "text":
                    c0[0]["text"] = (c0[0].get("text") or "") + "\n\n" + tool_block
                else:
                    hf_messages.insert(0, {"role": "system", "content": [{"type": "text", "text": tool_block}]})
            else:
                hf_messages.insert(0, {"role": "system", "content": [{"type": "text", "text": tool_block}]})
        fb_kw = {
            "add_generation_prompt": True,
            "tokenize": True,
            "return_dict": True,
            "return_tensors": "pt",
        }
        inputs = _processor.apply_chat_template(hf_messages, **fb_kw)

    device = next(_model.parameters()).device
    inputs = inputs.to(device)

    input_len = int(inputs["input_ids"].shape[-1])
    pad_id = _processor.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = _processor.tokenizer.eos_token_id

    do_sample = bool(req.temperature and req.temperature > 1e-6)
    gen_kw: dict[str, Any] = {
        **inputs,
        "max_new_tokens": max_tokens,
        "do_sample": do_sample,
        "pad_token_id": pad_id,
    }
    if do_sample:
        gen_kw["temperature"] = float(req.temperature)

    with torch.inference_mode():
        out = _model.generate(**gen_kw)

    new_ids = out[0, input_len:]
    raw = _processor.tokenizer.decode(new_ids, skip_special_tokens=False)

    log.debug("Raw completion (head): %s", raw[:500])

    reasoning_text = _gemma_thought_reasoning(raw)
    content, tool_calls = _parse_tool_calls(raw)

    message: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning_text is not None:
        message["reasoning"] = reasoning_text
        message["reasoning_content"] = reasoning_text
    if tool_calls:
        message["tool_calls"] = tool_calls

    finish_reason = "tool_calls" if tool_calls else "stop"
    if not tool_calls and int(new_ids.shape[0]) >= max_tokens:
        finish_reason = "length"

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
        "usage": {
            "prompt_tokens": input_len,
            "completion_tokens": int(new_ids.shape[0]),
            "total_tokens": input_len + int(new_ids.shape[0]),
        },
    }


app = FastAPI(title="HF chat (Gemma 3 / Qwen3.5)")
_executor = ThreadPoolExecutor(max_workers=1)


class ChatRequest(BaseModel):
    model: str = DEFAULT_MODEL_ID
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    temperature: float | None = None
    max_tokens: int | None = None
    enable_thinking: bool | None = None
    model_config = {"extra": "allow"}


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatRequest):
    loop = asyncio.get_running_loop()
    result = await loop.run_in_executor(_executor, _generate_sync, req)
    return JSONResponse(content=result)


@app.get("/v1/models")
async def list_models():
    return {"data": [{"id": _served_model_id, "object": "model"}]}


def main() -> None:
    global _processor, _model
    p = argparse.ArgumentParser(description="HF Gemma 3 / Qwen3.5 OpenAI-compatible chat server (quantized)")
    p.add_argument("--model", default=DEFAULT_MODEL_ID, help="HF model id (base or pre-quantized hub repo)")
    p.add_argument(
        "--family",
        choices=("auto", "gemma3", "qwen3_5"),
        default="auto",
        help="Model class to load; auto uses model id and config.model_type when possible.",
    )
    p.add_argument(
        "--quant",
        choices=("4bit", "8bit", "none"),
        default="4bit",
        help="BitsAndBytes quant for full-precision hub weights; use ``none`` with pre-4bit repos.",
    )
    p.add_argument("--port", type=int, default=1235)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--log-level", default="info")
    args = p.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level.upper()))
    _load_model(args.model, args.quant, args.family)
    print(
        f"HF chat server: model={args.model} backend={_backend} "
        f"quant={args.quant} → http://{args.host}:{args.port}/v1/chat/completions"
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
