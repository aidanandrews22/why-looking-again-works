"""Run aidan_vision on a DocVQA manifest; persist full artifacts + ANLS (additive entrypoint)."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import traceback
from pathlib import Path
from typing import Any

from .._debug import debug_enabled, enable_debug_from_cli
from ..config import OASConfig
from ..agent import run_oas

from .docvqa_anls import anls_for_question
from .docvqa_manifest import build_manifest_from_hf, build_manifest_from_jsonl


def _load_manifest(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text())


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))


def _sample_dir(root: Path, index: int) -> Path:
    return root / f"sample_{index:05d}"


def _build_config(ns: argparse.Namespace) -> OASConfig:
    max_turns = 3 if ns.single_pass else ns.max_turns
    max_roi_calls = 1 if ns.single_pass and ns.max_roi_calls is None else ns.max_roi_calls
    return OASConfig(
        agent_model=ns.agent_model,
        agent_base_url=ns.agent_base_url,
        agent_api_key=ns.agent_api_key,
        vlm_backend=ns.vlm_backend,
        vlm_model=ns.vlm_model,
        max_turns=max_turns,
        baseline=ns.baseline,
        single_pass=ns.single_pass,
        roi_output_mode=ns.roi_output_mode,
        max_roi_calls=max_roi_calls,
    )


def _manifest_for_run(ns: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    provenance: dict[str, Any] = {}
    if ns.manifest:
        path = Path(ns.manifest).resolve()
        rows = _load_manifest(path)
        end = None if ns.limit is None else ns.start + ns.limit
        rows = rows[ns.start : end]
        provenance["manifest_path"] = str(path)
        provenance["slice_start"] = ns.start
        provenance["slice_limit"] = ns.limit
        return rows, provenance
    if ns.from_hf:
        cache = Path(ns.hf_image_cache).resolve()
        rows = build_manifest_from_hf(
            split=ns.from_hf,
            limit=ns.limit,
            image_cache=cache,
            start=ns.start,
        )
        provenance["source"] = "lmms-lab/DocVQA"
        provenance["split"] = ns.from_hf
        provenance["image_cache"] = str(cache)
        return rows, provenance
    if ns.from_jsonl:
        rows, skipped = build_manifest_from_jsonl(
            jsonl_path=Path(ns.from_jsonl).resolve(),
            image_root=Path(ns.image_root).resolve(),
            limit=ns.limit,
            skip_missing=ns.skip_missing,
            start=ns.start,
        )
        provenance["source"] = "jsonl"
        provenance["jsonl"] = str(Path(ns.from_jsonl).resolve())
        provenance["image_root"] = str(Path(ns.image_root).resolve())
        provenance["skipped_missing_images"] = skipped
        return rows, provenance
    raise SystemExit("Provide --manifest, or --from-hf, or --from-jsonl + --image-root")


def main() -> None:
    p = argparse.ArgumentParser(description="DocVQA benchmark for aidan_vision (full artifact dump)")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--manifest", type=str, help="JSON list from docvqa_manifest (hf|jsonl)")
    src.add_argument("--from-hf", choices=("validation", "test"), help="Build manifest from lmms-lab/DocVQA")
    src.add_argument("--from-jsonl", type=str, help="VisCoT-style docvqa JSONL")

    p.add_argument("--image-root", type=str, help="With --from-jsonl: directory containing page images")
    p.add_argument("--skip-missing", action="store_true", help="With --from-jsonl: skip rows with no image file")
    p.add_argument("--hf-image-cache", default="output/docvqa_hf_image_cache")
    p.add_argument("--start", type=int, default=0, help="Row offset (HF index or JSONL doc-line index)")
    p.add_argument("--limit", type=int, default=None, help="Max samples to run")

    p.add_argument("--output-dir", type=str, default=None, help="Run root (default: output/docvqa_<timestamp>)")
    p.add_argument("--continue-on-error", action="store_true", help="Record failures and proceed")
    p.add_argument("--dry-run", action="store_true", help="Write manifest copy + header only; no model calls")

    p.add_argument("--agent-model", default="gpt-5.4")
    p.add_argument("--agent-base-url", default=None)
    p.add_argument("--agent-api-key", default=None, help="Prefer env OPENAI_API_KEY / AGENT_API_KEY")
    p.add_argument("--vlm-backend", default="openrouter", choices=["openrouter", "local"])
    p.add_argument(
        "--vlm-model",
        default="",
        help="VLM id (OpenRouter slug or HF id for --vlm-backend local), e.g. "
        "Qwen/Qwen3-VL-8B-Instruct-FP8, Qwen/Qwen2.5-VL-7B-Instruct, Qwen/Qwen3-VL-8B-Thinking-FP8",
    )
    p.add_argument("--max-turns", type=int, default=50)
    p.add_argument("--baseline", action="store_true", default=False)
    p.add_argument("--single-pass", action="store_true", default=False)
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
        help="Verbose stderr (AIDAN_VISION_DEBUG=1): VLM + extract_roi; failed tools get tool_error in run.json",
    )

    ns = p.parse_args()
    if ns.debug:
        enable_debug_from_cli()
    if ns.from_jsonl and not ns.image_root:
        p.error("--from-jsonl requires --image-root")

    rows, provenance = _manifest_for_run(ns)

    run_root = (
        Path(ns.output_dir).resolve()
        if ns.output_dir
        else Path(f"output/docvqa_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}").resolve()
    )
    run_root.mkdir(parents=True, exist_ok=True)

    config = _build_config(ns)
    header = {
        "created_at": dt.datetime.now(dt.UTC).isoformat(),
        "run_root": str(run_root),
        "provenance": provenance,
        "sample_count": len(rows),
        "config": {
            "agent_model": config.agent_model,
            "agent_base_url": config.agent_base_url,
            "vlm_backend": config.vlm_backend,
            "vlm_model": config.vlm_model or None,
            "max_turns": config.max_turns,
            "baseline": config.baseline,
            "single_pass": config.single_pass,
            "roi_output_mode": config.roi_output_mode,
            "max_roi_calls": config.max_roi_calls,
            "debug": debug_enabled(),
        },
        "dry_run": ns.dry_run,
    }
    _write_json(run_root / "run_header.json", header)
    _write_json(run_root / "manifest_resolved.json", rows)

    if ns.dry_run:
        print(f"Dry run: wrote header + manifest ({len(rows)} samples) → {run_root}")
        return

    if debug_enabled():
        print("Debug: AIDAN_VISION_DEBUG on — stderr will show VLM/extract_roi details; run.json may include tool_error")

    anls_values: list[float] = []
    index_rows: list[dict[str, Any]] = []

    for i, sample in enumerate(rows, start=1):
        sdir = _sample_dir(run_root, i)
        question = sample["question"]
        image_path = sample["image_path"]
        answers: list[str] = list(sample.get("answers") or [])
        primary_gt = answers[0] if answers else ""

        meta = {
            "sample_index": i,
            "sample_id": sample.get("sample_id"),
            "source_record": sample,
            "ground_truth": {
                "answers": answers,
                "primary": primary_gt,
            },
            "prediction": None,
            "anls": None,
            "error": None,
        }
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / "question.txt").write_text(question + "\n")
        _write_json(sdir / "metadata.json", meta)

        print(f"--- sample {i}/{len(rows)} ---\nQ: {question[:120]!r}…" if len(question) > 120 else f"--- sample {i}/{len(rows)} ---\nQ: {question}")

        try:
            answer = run_oas(
                image_path,
                question,
                config=config,
                run_dir=sdir,
                ground_truth=primary_gt,
            )
            score = anls_for_question(answer, answers)
            anls_values.append(score)
            meta["prediction"] = {"final_text": answer}
            meta["anls"] = score
            _write_json(sdir / "metadata.json", meta)
            print(f"ANLS: {score:.4f}\nSaved → {sdir}\n")
            index_rows.append(
                {
                    "sample_index": i,
                    "sample_id": sample.get("sample_id"),
                    "dir": str(sdir),
                    "anls": score,
                    "ok": True,
                }
            )
        except Exception as e:
            err = {"type": type(e).__name__, "message": str(e), "traceback": traceback.format_exc()}
            meta["error"] = err
            _write_json(sdir / "metadata.json", meta)
            _write_json(sdir / "error.json", err)
            print(f"ERROR: {e}\n")
            index_rows.append(
                {
                    "sample_index": i,
                    "sample_id": sample.get("sample_id"),
                    "dir": str(sdir),
                    "anls": None,
                    "ok": False,
                }
            )
            if not ns.continue_on_error:
                _write_json(
                    run_root / "summary_partial.json",
                    {
                        "mean_anls": sum(anls_values) / len(anls_values) if anls_values else None,
                        "completed": len(anls_values),
                        "failed_at_sample": i,
                        "index": index_rows,
                    },
                )
                raise

    summary = {
        "mean_anls": sum(anls_values) / len(anls_values) if anls_values else None,
        "completed_with_score": len(anls_values),
        "total_samples": len(rows),
        "index": index_rows,
    }
    _write_json(run_root / "summary.json", summary)
    print(f"Mean ANLS (completed): {summary['mean_anls']}")
    print(f"Done → {run_root}")


if __name__ == "__main__":
    main()
