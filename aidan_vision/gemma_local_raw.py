#!/usr/bin/env python3
"""Local ExLlama inference only — no HTTP server. Mirrors gemma_server template + generate().

Run in conda env ``gemma`` (same as ``gemma_server.py``).

Prints the exact prompt string passed to ``Generator.generate`` and the raw completion
(``completion_only=True``, same as the OpenAI handler). Stops match the server: canonical
``<eos>`` plus the string ``<turn|>`` (Gemma end-of-turn; ``<eos>`` alone is often never
sampled). Use ``--no-turn-stop`` / ``--no-eos-stop`` to debug runaway generation.

Examples:
  conda activate gemma
  python gemma_local_raw.py --text "Say only: hello."
  python gemma_local_raw.py --image ./base.png --text "What color dominates?"
  python gemma_local_raw.py --tools tools.json --text "Call extract_roi for the patio."
  python gemma_local_raw.py --messages-json conv.json --prompt-out /tmp/prompt.txt
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
from pathlib import Path
from typing import Any

from PIL import Image
from huggingface_hub import snapshot_download
from exllamav3 import Config, Model, Cache, Tokenizer
from exllamav3.cache import CacheLayer_quant
from exllamav3.generator import Generator
from exllamav3.generator.sampler.presets import ArgmaxSampler

MODEL_ID = "turboderp/gemma-4-31b-it-exl3"
REVISION = "5.00bpw"
MAX_SEQ_LEN = 10240
DEFAULT_MAX_NEW = 4096
# Matches Gemma-4 chat template / tokenizer eot: assistant turn ends here; `<eos>` is often absent.
GEMMA_TURN_END = "<turn|>"


def _decode_data_url(data_url: str) -> Image.Image:
    _, b64 = data_url.split(",", 1)
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")


def _image_to_data_url(path: Path) -> str:
    raw = path.read_bytes()
    b64 = base64.standard_b64encode(raw).decode("ascii")
    suf = path.suffix.lower()
    mime = "image/png" if suf == ".png" else "image/jpeg"
    return f"data:{mime};base64,{b64}"


def process_messages(
    messages: list[dict[str, Any]],
    vision_model: Model,
    tokenizer: Tokenizer,
) -> tuple[list[dict[str, Any]], list]:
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


def _repeat_hint(s: str, chunk: int = 80) -> str:
    if len(s) < chunk * 3:
        return "(short)"
    tail = s[-chunk:]
    return f"count of last-{chunk}-char substring in output: {len(re.findall(re.escape(tail), s))}"


def main() -> None:
    p = argparse.ArgumentParser(description="Local Gemma raw prompt + completion (no server)")
    p.add_argument("--text", default="", help="User message (if not using --messages-json)")
    p.add_argument("--system", default=None, help="Optional system message")
    p.add_argument("--image", type=Path, default=None, help="Image path (PNG/JPEG)")
    p.add_argument("--messages-json", type=Path, default=None, help="Full messages JSON list (OpenAI-style)")
    p.add_argument("--tools", type=Path, default=None, help="JSON file: tools array for chat template")
    p.add_argument(
        "--enable-thinking",
        default=True,
        action="store_true",
        help="Pass enable_thinking=True to HF chat template (Gemma-4: <|think|> + no empty thought channel)",
    )
    p.add_argument(
        "--no-enable-thinking",
        action="store_true",
        help="Pass enable_thinking=False explicitly (default is omit; Jinja treats as false)",
    )
    p.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW)
    p.add_argument("--stop-on-loop", default="256,8", help="window,min_reps for ExLlama stop_on_loop, or 'none'")
    p.add_argument(
        "--no-eos-stop",
        action="store_true",
        help="Omit canonical <eos> token id from stop_conditions (still stops on <turn|> unless --no-turn-stop)",
    )
    p.add_argument(
        "--no-turn-stop",
        action="store_true",
        help="Omit <turn|> string stop (still stops on <eos> unless --no-eos-stop)",
    )
    p.add_argument("--completion-with-prompt", action="store_true", help="Also run completion_only=False once")
    p.add_argument("--prompt-out", type=Path, default=None, help="Write full prompt string to this file")
    p.add_argument("--raw-out", type=Path, default=None, help="Write completion_only output to this file")
    args = p.parse_args()
    if args.enable_thinking and args.no_enable_thinking:
        p.error("Use only one of --enable-thinking / --no-enable-thinking")

    if args.messages_json:
        messages = json.loads(args.messages_json.read_text())
    else:
        if not args.text:
            p.error("Provide --text or --messages-json")
        user_content: str | list = args.text
        if args.image:
            user_content = [
                {"type": "input_text", "text": args.text},
                {"type": "input_image", "image_url": {"url": _image_to_data_url(args.image)}},
            ]
        messages = []
        if args.system:
            messages.append({"role": "system", "content": args.system})
        messages.append({"role": "user", "content": user_content})

    tools = json.loads(args.tools.read_text()) if args.tools else None

    print("Loading model (first run may download weights)…")
    model_dir = snapshot_download(MODEL_ID, revision=REVISION)
    config = Config.from_directory(model_dir)
    text_model = Model.from_config(config, component="text")
    vision_model = Model.from_config(config, component="vision")
    cache = Cache(
        text_model, max_num_tokens=MAX_SEQ_LEN, layer_type=CacheLayer_quant, k_bits=6, v_bits=6
    )
    text_model.load()
    vision_model.load()
    tokenizer = Tokenizer.from_config(config)
    generator = Generator(model=text_model, cache=cache, tokenizer=tokenizer)
    sampler = ArgmaxSampler()

    stop_conditions: list[int | str] = []
    if not args.no_eos_stop and isinstance(tokenizer.eos_token_id, int):
        stop_conditions.append(tokenizer.eos_token_id)
    if not args.no_turn_stop:
        stop_conditions.append(GEMMA_TURN_END)

    sol: tuple[int, int] | None
    if args.stop_on_loop.lower() == "none":
        sol = None
    else:
        a, b = args.stop_on_loop.split(",", 1)
        sol = (int(a.strip()), int(b.strip()))

    cleaned, embeddings = process_messages(messages, vision_model, tokenizer)

    template_kwargs: dict[str, Any] = {"add_generation_prompt": True}
    if tools:
        template_kwargs["tools"] = tools
    if args.enable_thinking:
        template_kwargs["enable_thinking"] = True
    elif args.no_enable_thinking:
        template_kwargs["enable_thinking"] = False

    try:
        prompt = tokenizer.hf_render_chat_template(cleaned, **template_kwargs)
    except (TypeError, Exception) as e:
        print("hf_render_chat_template failed:", e)
        if tools:
            raise
        fb_kw: dict[str, Any] = {"add_generation_prompt": True}
        if args.enable_thinking:
            fb_kw["enable_thinking"] = True
        elif args.no_enable_thinking:
            fb_kw["enable_thinking"] = False
        prompt = tokenizer.hf_render_chat_template(cleaned, **fb_kw)

    if args.prompt_out:
        args.prompt_out.write_text(prompt, encoding="utf-8")
        print(f"Wrote full prompt ({len(prompt)} chars) → {args.prompt_out}")
    else:
        print("\n=== PROMPT (character length) ===", len(prompt))
        print("--- prompt (full) ---\n", prompt, sep="")

    prompt_ids = tokenizer.encode(
        prompt, encode_special_tokens=True, add_bos=False, embeddings=embeddings or None
    )
    print("\n=== PROMPT TOKEN TENSORS ===", "shape", getattr(prompt_ids, "shape", type(prompt_ids)))

    gen_kw: dict[str, Any] = {
        "prompt": prompt,
        "embeddings": embeddings if embeddings else None,
        "max_new_tokens": args.max_new_tokens,
        "sampler": sampler,
        "encode_special_tokens": True,
        "add_bos": False,
        "completion_only": True,
        "stop_conditions": stop_conditions or None,
        "stop_on_loop": sol,
        "return_last_results": True,
    }

    out, last = generator.generate(**gen_kw)

    print("\n=== RAW COMPLETION (completion_only=True, same as gemma_server) ===")
    print("length chars:", len(out))
    print(_repeat_hint(out))
    print("\n--- completion (full) ---\n", out, sep="")
    if args.raw_out:
        args.raw_out.write_text(out, encoding="utf-8")
        print(f"\nWrote full completion → {args.raw_out}")

    print("\n=== LAST generate() RESULT (eos / stop) ===")
    print(last)

    if args.completion_with_prompt:
        full = generator.generate(
            prompt=prompt,
            embeddings=embeddings if embeddings else None,
            max_new_tokens=args.max_new_tokens,
            sampler=sampler,
            encode_special_tokens=True,
            add_bos=False,
            completion_only=False,
            stop_conditions=stop_conditions or None,
            stop_on_loop=sol,
        )
        print("\n=== completion_only=False (prompt+completion, legacy bug shape) ===")
        print("length chars:", len(full))
        print("\n--- completion (full) ---\n", full, sep="")


if __name__ == "__main__":
    main()
