"""Dry manifest builders for V*Bench and CV-Bench probes."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path
from typing import Any, Callable, Iterable

from PIL import Image

from .probe_matrix import write_probe_matrix

VSTAR_DATASET = "craigwu/vstar_bench"
CVBENCH_DATASET = "nyu-visionx/CV-Bench"

PRIMARY_PROBE_CONDITIONS = [
    "direct",
    "single_roi_crop_only",
    "iterative_roi_crop_only",
    "iterative_roi_full_tool",
]


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))


def _save_image(path: Path, image_obj: Image.Image) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = image_obj.convert("RGB") if hasattr(image_obj, "convert") else image_obj
    im.save(path)


def answer_letter(answer: str) -> str:
    text = str(answer).strip()
    if len(text) >= 3 and text[0] == "(" and text[2] == ")":
        return text[1].upper()
    return text.strip("()").upper()


def choice_text(answer: str, choices: list[str] | None) -> str | None:
    if not choices:
        return None
    letter = answer_letter(answer)
    if len(letter) != 1:
        return None
    idx = ord(letter) - ord("A")
    if 0 <= idx < len(choices):
        return str(choices[idx])
    return None


def vstar_manifest_row(
    ex: dict[str, Any],
    *,
    row_index: int,
    image_path: Path,
) -> dict[str, Any]:
    label = answer_letter(str(ex["label"]))
    return {
        "sample_id": f"vstar:{ex.get('question_id', row_index)}",
        "dataset": "vstar",
        "source": VSTAR_DATASET,
        "split": "test",
        "row_index": row_index,
        "image_path": str(image_path.resolve()),
        "question": str(ex["text"]).strip(),
        "answers": [label],
        "answer_label": label,
        "category": ex.get("category"),
        "question_id": str(ex.get("question_id", "")),
        "source_image": ex.get("image"),
    }


def cvbench_manifest_row(
    ex: dict[str, Any],
    *,
    row_index: int,
    config: str,
    image_path: Path,
) -> dict[str, Any]:
    label = answer_letter(str(ex["answer"]))
    text = choice_text(label, list(ex.get("choices") or []))
    answers = [label, f"({label})"]
    if text is not None:
        answers.append(text)
    return {
        "sample_id": f"cvbench:{config}:{ex.get('idx', row_index)}",
        "dataset": "cv-bench",
        "source": CVBENCH_DATASET,
        "config": config,
        "split": "test",
        "row_index": row_index,
        "image_path": str(image_path.resolve()),
        "question": str(ex.get("prompt") or ex["question"]).strip(),
        "answers": answers,
        "answer_label": label,
        "answer_text": text,
        "choices": list(ex.get("choices") or []),
        "type": ex.get("type"),
        "task": ex.get("task"),
        "filename": ex.get("filename"),
        "source_dataset": ex.get("source_dataset"),
        "source_filename": ex.get("source_filename"),
        "target_class": ex.get("target_class"),
        "target_size": ex.get("target_size"),
        "bbox": ex.get("bbox"),
    }


def _slice_rows(rows: list[Any], *, start: int, limit: int | None) -> list[Any]:
    end = None if limit is None else start + limit
    return rows[start:end]


def build_manifest_from_vstar(
    *,
    image_cache: Path,
    start: int = 0,
    limit: int | None = None,
    image_resolver: Callable[[str], Path] | None = None,
) -> list[dict[str, Any]]:
    """Build V*Bench manifest rows. Downloads images only when resolver is omitted."""

    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    ds = load_dataset(VSTAR_DATASET, split="test")
    rows: list[dict[str, Any]] = []
    resolver = image_resolver
    if resolver is None:
        resolver = lambda rel: Path(hf_hub_download(repo_id=VSTAR_DATASET, repo_type="dataset", filename=rel))
    selected = _slice_rows(list(range(len(ds))), start=start, limit=limit)
    for out_index, ds_index in enumerate(selected, start=start):
        ex = ds[ds_index]
        rel_image = str(ex["image"])
        source_path = resolver(rel_image)
        cached_path = image_cache / rel_image
        cached_path.parent.mkdir(parents=True, exist_ok=True)
        if not cached_path.exists():
            shutil.copyfile(source_path, cached_path)
        rows.append(vstar_manifest_row(ex, row_index=out_index, image_path=cached_path))
    return rows


def load_cvbench_rows(config: str) -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset(CVBENCH_DATASET, config, split="test")
    return [dict(ds[i]) for i in range(len(ds))]


def _cvbench_task_buckets(
    rows_by_config: dict[str, list[dict[str, Any]]],
) -> dict[tuple[str, str], list[tuple[int, dict[str, Any]]]]:
    buckets: dict[tuple[str, str], list[tuple[int, dict[str, Any]]]] = {}
    for config in sorted(rows_by_config):
        for row_index, row in enumerate(rows_by_config[config]):
            task = str(row.get("task") or "unknown")
            buckets.setdefault((config, task), []).append((row_index, row))
    return buckets


def sample_cvbench_examples_per_task(
    rows_by_config: dict[str, list[dict[str, Any]]],
    *,
    per_task: int,
    seed: int,
) -> list[tuple[str, int, dict[str, Any]]]:
    """Return deterministic CV-Bench examples with a fixed count per config/task stratum."""

    rng = random.Random(seed)
    selected: list[tuple[str, int, dict[str, Any]]] = []
    buckets = _cvbench_task_buckets(rows_by_config)
    for config, task in sorted(buckets):
        bucket = list(buckets[(config, task)])
        rng.shuffle(bucket)
        selected.extend((config, row_index, row) for row_index, row in bucket[:per_task])
    return selected


def sample_cvbench_examples_total(
    rows_by_config: dict[str, list[dict[str, Any]]],
    *,
    total: int,
    seed: int,
) -> list[tuple[str, int, dict[str, Any]]]:
    """Return a deterministic total-sized sample balanced across config/task strata."""

    if total < 1:
        raise ValueError("total must be positive")
    buckets = _cvbench_task_buckets(rows_by_config)
    strata = sorted(buckets)
    if not strata:
        return []
    base, extra = divmod(total, len(strata))
    rng = random.Random(seed)
    selected: list[tuple[str, int, dict[str, Any]]] = []
    for offset, (config, task) in enumerate(strata):
        n = base + (1 if offset < extra else 0)
        bucket = list(buckets[(config, task)])
        rng.shuffle(bucket)
        selected.extend((config, row_index, row) for row_index, row in bucket[:n])
    return selected


def build_manifest_from_cvbench(
    *,
    image_cache: Path,
    total: int | None = 30,
    per_task: int | None = None,
    seed: int = 20260708,
    configs: Iterable[str] = ("2D", "3D"),
    rows_by_config: dict[str, list[dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    rows_by_config = rows_by_config or {config: load_cvbench_rows(config) for config in configs}
    if per_task is not None:
        selected = sample_cvbench_examples_per_task(rows_by_config, per_task=per_task, seed=seed)
    elif total is not None:
        selected = sample_cvbench_examples_total(rows_by_config, total=total, seed=seed)
    else:
        raise ValueError("Provide either total or per_task for CV-Bench sampling")
    manifest: list[dict[str, Any]] = []
    for manifest_index, (config, row_index, ex) in enumerate(selected):
        image_path = image_cache / config / f"{str(ex.get('task') or 'unknown').lower()}_{row_index:05d}.png"
        _save_image(image_path, ex["image"])
        manifest.append(cvbench_manifest_row(ex, row_index=row_index, config=config, image_path=image_path))
        manifest[-1]["manifest_index"] = manifest_index
    return manifest


def build_primary_probe_manifest(
    *,
    image_cache: Path,
    vstar_limit: int = 30,
    cvbench_total: int = 30,
    cvbench_per_task: int | None = None,
    cvbench_seed: int = 20260708,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    vstar_rows = build_manifest_from_vstar(
        image_cache=image_cache / "vstar",
        limit=vstar_limit,
    )
    cvbench_rows = build_manifest_from_cvbench(
        image_cache=image_cache / "cvbench",
        total=cvbench_total,
        per_task=cvbench_per_task,
        seed=cvbench_seed,
    )
    provenance = {
        "schema": "aidan_vision.primary_probe_manifest.v1",
        "vstar": {
            "dataset": VSTAR_DATASET,
            "split": "test",
            "start": 0,
            "limit": vstar_limit,
        },
        "cvbench": {
            "dataset": CVBENCH_DATASET,
            "configs": ["2D", "3D"],
            "split": "test",
            "total": cvbench_total,
            "per_task": cvbench_per_task,
            "seed": cvbench_seed,
        },
        "model_calls_started": False,
    }
    return [*vstar_rows, *cvbench_rows], provenance


def main() -> None:
    p = argparse.ArgumentParser(description="Build a V*Bench/CV-Bench dry probe manifest and run matrix")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--image-cache", default="output/primary_probe_image_cache")
    p.add_argument("--vstar-limit", type=int, default=30)
    p.add_argument("--cvbench-total", type=int, default=30)
    p.add_argument("--cvbench-per-task", type=int, default=None)
    p.add_argument("--cvbench-seed", type=int, default=20260708)
    p.add_argument("--condition", action="append", dest="conditions", help="Condition name; repeatable")
    ns = p.parse_args()

    conditions = ns.conditions or PRIMARY_PROBE_CONDITIONS
    rows, provenance = build_primary_probe_manifest(
        image_cache=Path(ns.image_cache).resolve(),
        vstar_limit=ns.vstar_limit,
        cvbench_total=ns.cvbench_total,
        cvbench_per_task=ns.cvbench_per_task,
        cvbench_seed=ns.cvbench_seed,
    )
    out_dir = Path(ns.output_dir).resolve()
    write_probe_matrix(
        out_dir=out_dir,
        rows=rows,
        condition_names=conditions,
        provenance=provenance,
    )
    _write_json(out_dir / "manifest_provenance.json", provenance)
    print(f"Dry probe manifest: {len(rows)} samples -> {out_dir}")


if __name__ == "__main__":
    main()
