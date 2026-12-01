#!/usr/bin/env python3
"""Run inside conda env `gemma` (ExLlamaV3 + compatible pydantic). Not `argus`.

Usage:
  conda activate gemma
  python diagnose_gemma_gen.py
  python diagnose_gemma_gen.py --generate   # needs GPU + full model load
"""

from __future__ import annotations

import argparse

MODEL_ID = "turboderp/gemma-4-31b-it-exl3"
REVISION = "5.00bpw"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--generate", action="store_true", help="Load model and run short generate() tests")
    args = p.parse_args()

    from huggingface_hub import snapshot_download
    from exllamav3 import Config, Tokenizer

    model_dir = snapshot_download(MODEL_ID, revision=REVISION)
    config = Config.from_directory(model_dir)
    tokenizer = Tokenizer.from_config(config)

    print("=== tokenizer / config EOS ===")
    print("tokenizer.eos_token_id:", tokenizer.eos_token_id)
    print("tokenizer.eos_token repr:", repr(tokenizer.eos_token))
    print("config.eos_token_id:", config.eos_token_id)
    print("config.eos_token_id_list:", getattr(config, "eos_token_id_list", None))

    messages = [{"role": "user", "content": "Say only: hello."}]
    prompt = tokenizer.hf_render_chat_template(messages, add_generation_prompt=True)
    print("\n=== chat template (tail 500 chars) ===")
    print(repr(prompt[-500:]))

    if not args.generate:
        print("\n(--generate not set: skipping model load.)")
        return

    from exllamav3 import Model, Cache
    from exllamav3.cache import CacheLayer_quant
    from exllamav3.generator import Generator
    from exllamav3.generator.sampler.presets import ArgmaxSampler

    MAX_SEQ_LEN = 10240
    text_model = Model.from_config(config, component="text")
    cache = Cache(
        text_model, max_num_tokens=MAX_SEQ_LEN, layer_type=CacheLayer_quant, k_bits=6, v_bits=6
    )
    print("\nLoading text weights…")
    text_model.load()
    generator = Generator(model=text_model, cache=cache, tokenizer=tokenizer)
    sampler = ArgmaxSampler()

    def run_case(label: str, **kwargs) -> None:
        out, meta = generator.generate(
            prompt=prompt,
            max_new_tokens=128,
            sampler=sampler,
            encode_special_tokens=True,
            add_bos=False,
            return_last_results=True,
            **kwargs,
        )
        print(f"\n--- {label} ---")
        print("output len (chars):", len(out))
        print("output head (300 chars):", repr(out[:300]))
        print("output tail (300 chars):", repr(out[-300:]))
        print("last_results:", meta)

    run_case("default (completion_only=False, no stop_conditions)")
    run_case("completion_only=True", completion_only=True)
    eos_list = list(dict.fromkeys([x for x in (config.eos_token_id_list or []) if x is not None]))
    if tokenizer.eos_token_id is not None and tokenizer.eos_token_id not in eos_list:
        eos_list.append(tokenizer.eos_token_id)
    run_case(
        f"completion_only=True + stop_conditions eos ids {eos_list}",
        completion_only=True,
        stop_conditions=eos_list,
    )


if __name__ == "__main__":
    main()
