"""Dry run-matrix writer for benchmark probes; never invokes models."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

from .conditions import estimate_condition_calls, get_condition


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))


def build_probe_matrix(rows: list[dict[str, Any]], condition_names: list[str]) -> dict[str, Any]:
    runs: list[dict[str, Any]] = []
    for row_index, row in enumerate(rows):
        for condition in condition_names:
            spec = get_condition(condition)
            runs.append(
                {
                    "run_id": f"{row.get('sample_id', row_index)}::{condition}",
                    "row_index": row_index,
                    "sample_id": row.get("sample_id"),
                    "dataset": row.get("dataset") or row.get("source"),
                    "condition": condition,
                    "runnable": spec.runnable,
                    "reason_not_runnable": spec.reason_not_runnable,
                    "config_overrides": {
                        "baseline": spec.baseline,
                        "single_pass": spec.single_pass,
                        "roi_output_mode": spec.roi_output_mode,
                        "max_roi_calls": spec.max_roi_calls,
                    },
                }
            )
    return {
        "schema": "aidan_vision.probe_matrix.v1",
        "created_at": dt.datetime.now(dt.UTC).isoformat(),
        "sample_count": len(rows),
        "conditions": [get_condition(name).to_dict() for name in condition_names],
        "estimate": estimate_condition_calls(len(rows), condition_names),
        "runs": runs,
    }


def write_probe_matrix(
    *,
    out_dir: Path,
    rows: list[dict[str, Any]],
    condition_names: list[str],
    provenance: dict[str, Any],
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    matrix = build_probe_matrix(rows, condition_names)
    header = {
        "schema": "aidan_vision.probe_header.v1",
        "created_at": matrix["created_at"],
        "provenance": provenance,
        "dry_run": True,
        "model_calls_started": False,
        "sample_count": len(rows),
        "condition_names": condition_names,
    }
    _write_json(out_dir / "run_header.json", header)
    _write_json(out_dir / "manifest_resolved.json", rows)
    _write_json(out_dir / "run_matrix.json", matrix)
    _write_json(out_dir / "compute_estimate.json", matrix["estimate"])
    return out_dir
