"""Build DocVQA benchmark manifests (HF or local VisCoT-style JSONL + image root)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _pil_save(path: Path, image_obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = image_obj
    if hasattr(im, "convert"):
        im = im.convert("RGB")
    im.save(path)


def build_manifest_from_hf(
    *,
    split: str,
    limit: int | None,
    image_cache: Path,
    start: int = 0,
) -> list[dict[str, Any]]:
    """Rows for ``lmms-lab/DocVQA`` (config ``DocVQA``). Requires ``datasets``."""
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise ImportError(
            "Install benchmark extras: pip install 'aidan_vision[benchmark]' "
            "(or pip install datasets)"
        ) from e

    if split not in ("validation", "test"):
        raise ValueError("split must be 'validation' or 'test'")

    ds = load_dataset("lmms-lab/DocVQA", "DocVQA", split=split)
    image_cache.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    end = len(ds) if limit is None else min(len(ds), start + limit)
    for i in range(start, end):
        ex = ds[i]
        img_path = image_cache / f"{split}_{i:05d}.png"
        _pil_save(img_path, ex["image"])
        answers = [str(a) for a in (ex.get("answers") or []) if a is not None]
        rows.append(
            {
                "sample_id": f"hf:DocVQA:{split}:{i}",
                "source": "lmms-lab/DocVQA",
                "split": split,
                "row_index": i,
                "image_path": str(img_path.resolve()),
                "question": str(ex["question"]).strip(),
                "answers": answers,
                "question_id": str(ex.get("questionId", "")),
                "doc_id": ex.get("docId"),
                "ucsf_document_id": ex.get("ucsf_document_id"),
                "ucsf_document_page_no": ex.get("ucsf_document_page_no"),
                "question_types": ex.get("question_types"),
            }
        )
    return rows


def build_manifest_from_jsonl(
    *,
    jsonl_path: Path,
    image_root: Path,
    limit: int | None,
    skip_missing: bool,
    start: int = 0,
) -> tuple[list[dict[str, Any]], int]:
    """VisCoT ``docvqa_cot_train.jsonl`` style lines (``image``, ``question``, ``answer``, ...)."""
    rows: list[dict[str, Any]] = []
    skipped = 0
    doc_line_index = 0
    with jsonl_path.open() as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("dataset") and obj["dataset"] != "docvqa":
                continue
            if doc_line_index < start:
                doc_line_index += 1
                continue
            if limit is not None and len(rows) >= limit:
                break
            rel = obj["image"]
            img_path = (image_root / rel).resolve() if not Path(rel).is_absolute() else Path(rel)
            if not img_path.is_file():
                skipped += 1
                if skip_missing:
                    doc_line_index += 1
                    continue
                raise FileNotFoundError(f"Missing image for line {line_no}: {img_path}")
            answers = [obj["answer"]] + list(obj.get("possible_answers") or [])
            # de-dupe preserving order
            uniq: list[str] = []
            for a in answers:
                if a not in uniq:
                    uniq.append(a)
            rows.append(
                {
                    "sample_id": f"jsonl:{jsonl_path.name}:{line_no}",
                    "source": str(jsonl_path),
                    "split": obj.get("split", "unknown"),
                    "row_index": line_no,
                    "image_path": str(img_path),
                    "question": str(obj["question"]).strip(),
                    "answers": uniq,
                    "bboxs": obj.get("bboxs"),
                    "width": obj.get("width"),
                    "height": obj.get("height"),
                }
            )
            doc_line_index += 1
    return rows, skipped


def _cmd_hf(ns: argparse.Namespace) -> int:
    rows = build_manifest_from_hf(
        split=ns.split,
        limit=ns.limit,
        image_cache=Path(ns.image_cache).resolve(),
        start=ns.start,
    )
    out = Path(ns.out).resolve()
    out.write_text(json.dumps(rows, indent=2))
    print(f"Wrote {len(rows)} samples → {out}")
    return 0


def _cmd_jsonl(ns: argparse.Namespace) -> int:
    rows, skipped = build_manifest_from_jsonl(
        jsonl_path=Path(ns.jsonl).resolve(),
        image_root=Path(ns.image_root).resolve(),
        limit=ns.limit,
        skip_missing=ns.skip_missing,
        start=ns.start,
    )
    out = Path(ns.out).resolve()
    out.write_text(json.dumps(rows, indent=2))
    print(f"Wrote {len(rows)} samples → {out} (skipped missing: {skipped})")
    return 0


def main() -> None:
    p = argparse.ArgumentParser(description="Build DocVQA manifest JSON for aidan_vision benchmarks")
    sub = p.add_subparsers(dest="cmd", required=True)

    h = sub.add_parser("hf", help="lmms-lab/DocVQA (saves cached PNGs)")
    h.add_argument("--split", choices=("validation", "test"), default="validation")
    h.add_argument("--out", required=True)
    h.add_argument("--image-cache", default="output/docvqa_image_cache")
    h.add_argument("--limit", type=int, default=None)
    h.add_argument("--start", type=int, default=0)
    h.set_defaults(func=_cmd_hf)

    j = sub.add_parser("jsonl", help="VisCoT-style docvqa_cot_train.jsonl + image root")
    j.add_argument("--jsonl", required=True)
    j.add_argument("--image-root", required=True, help="Directory containing images (e.g. .../cot/docvqa)")
    j.add_argument("--out", required=True)
    j.add_argument("--limit", type=int, default=None)
    j.add_argument("--start", type=int, default=0)
    j.add_argument("--skip-missing", action="store_true", help="Skip rows whose image file is missing")
    j.set_defaults(func=_cmd_jsonl)

    ns = p.parse_args()
    sys.exit(ns.func(ns))


if __name__ == "__main__":
    main()
