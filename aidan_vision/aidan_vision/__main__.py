"""Entry point for `python -m aidan_vision`."""

from __future__ import annotations

import json
import argparse
import datetime
from pathlib import Path

from ._debug import debug_enabled, enable_debug_from_cli
from .config import OASConfig
from .agent import run_oas


def main() -> None:
    p = argparse.ArgumentParser(description="aidan_vision benchmark runner")
    p.add_argument("--agent-model", default="gpt-5.4")
    p.add_argument("--agent-base-url", default=None)
    p.add_argument("--agent-api-key", default=None)
    p.add_argument("--vlm-backend", default="openrouter", choices=["openrouter", "local"])
    p.add_argument(
        "--vlm-model",
        default="",
        help="HF/OpenRouter model id (local: e.g. Qwen/Qwen3-VL-8B-Instruct-FP8)",
    )
    p.add_argument("--max-turns", type=int, default=50)
    p.add_argument("--benchmark", default="/home/aidan/Code/Research/vlm-reasoning/vlm-from-scratch/argus/benchmark/benchmark1.json")
    p.add_argument("--output-dir", default=None)
    p.add_argument("--skip", type=int, nargs="*", default=[], help="Sample indices to skip (1-based)")
    p.add_argument("--baseline", action="store_true", default=False, help="Use baseline prompt")
    p.add_argument("--single-pass", action="store_true", default=False, help="Use single pass mode")
    p.add_argument(
        "--roi-output-mode",
        choices=["full", "crop_only", "label_only", "bbox_only", "prompt_only"],
        default="full",
        help="What extract_roi returns to the answer model; crop_only is the clean primary treatment.",
    )
    p.add_argument(
        "--max-roi-calls",
        type=int,
        default=None,
        help="Maximum ROI tool calls per sample; use 1 for single ROI and 3 for iterative probes.",
    )
    p.add_argument(
        "--debug",
        action="store_true",
        help="Verbose stderr logs (sets AIDAN_VISION_DEBUG=1): VLM + extract_roi + tool errors in run.json",
    )
    p.add_argument(
        "--sample",
        type=int,
        default=None,
        metavar="N",
        help="Run only benchmark sample N (1-based). Use one process per sample to maximize GPU memory recovery.",
    )
    p.add_argument(
        "--capture-vlm-attention",
        action="store_true",
        help="Local VLM only: save per-ROI attention tensors under run_dir/vlm_attention/ (see meta.json).",
    )
    p.add_argument(
        "--vlm-attention-layers",
        default="-1",
        metavar="SPEC",
        help="Comma-separated 0-based layer indices to save, or -1 for last layer only (saves VRAM).",
    )
    args = p.parse_args()

    if args.debug:
        enable_debug_from_cli()

    config = OASConfig(
        agent_model=args.agent_model,
        agent_base_url=args.agent_base_url,
        agent_api_key=args.agent_api_key,
        vlm_backend=args.vlm_backend,
        vlm_model=args.vlm_model,
        max_turns=(3 if args.single_pass else args.max_turns),
        baseline=args.baseline,
        single_pass=args.single_pass,
        roi_output_mode=args.roi_output_mode,
        max_roi_calls=(1 if args.single_pass and args.max_roi_calls is None else args.max_roi_calls),
        capture_vlm_attention=args.capture_vlm_attention,
        vlm_attention_layers=args.vlm_attention_layers,
    )

    benchmark_path = Path(args.benchmark).resolve()
    benchmark_json = json.loads(benchmark_path.read_text())

    run_root = Path(args.output_dir) if args.output_dir else Path(
        f"output/run_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    skip_set = set(args.skip)
    if args.sample is not None:
        if args.sample < 1 or args.sample > len(benchmark_json):
            p.error(f"--sample {args.sample} out of range (benchmark has {len(benchmark_json)} samples)")

    print(
        f"Config: agent={config.agent_model} vlm={config.vlm_backend}/{config.vlm_model or '(default)'} "
        f"roi_output_mode={config.roi_output_mode} max_roi_calls={config.max_roi_calls}"
    )
    if args.capture_vlm_attention and args.vlm_backend != "local":
        print("Note: --capture-vlm-attention only applies to --vlm-backend local (ignored here).")
    if debug_enabled():
        print("Debug: AIDAN_VISION_DEBUG is on (use --debug or export AIDAN_VISION_DEBUG=1)")
    print(f"Benchmark: {benchmark_path} ({len(benchmark_json)} samples)")
    print(f"Output: {run_root}\n")

    for i, sample in enumerate(benchmark_json, 1):
        if args.sample is not None and i != args.sample:
            continue
        if i in skip_set:
            continue
        print(f"--- Sample {i} ---")
        print(f"Question: {sample['question']}")

        sample_dir = run_root / f"sample_{i:02d}"
        answer = run_oas(
            sample["image_path"],
            sample["question"],
            config=config,
            run_dir=sample_dir,
            ground_truth=sample.get("ground_truth", ""),
        )

        print(f"Answer:       {answer}")
        print(f"Ground truth: {sample.get('ground_truth', '')}")
        print(f"Saved →       {sample_dir}\n")


if __name__ == "__main__":
    main()
