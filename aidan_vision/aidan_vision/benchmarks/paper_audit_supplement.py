"""Post-hoc analyses of Study 2 requested by the 2026-11-11 pre-arXiv review (not preregistered).

Reads the locked run through `paper_audit.collect_results` and writes `supplement.json` beside the
registered `analysis.json`. Every contrast uses the registered paired bootstrap and exact McNemar test;
none is Holm-corrected or used for a registered decision.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Sequence

from ..roi import get_padded_roi_bbox
from .paper_audit import MAIN, _key, _read, collect_results, load_lock, tile_boxes
from .paper_audit_analysis import (
    BLACK,
    DIRECT,
    FAMILIES,
    FULL,
    ORACLE,
    SELECTED,
    SHIFTED,
    TILES,
    TREEBENCH,
    ZOOMBENCH,
    _maybe_contrast,
    cross_planner_did,
)
from .probe_run import atomic_write_json

SEED = 20261113
PLANNERS = ("gemma", "qwen38", "luna")
H13_PAIR = ("gemma", "qwen38")


def _cell(rows: list[dict], planner: str, benchmark: str, grounder: str = "qwen25") -> list[dict]:
    return [r for r in rows if (r["planner"], r["benchmark"], r["grounder"]) == (planner, benchmark, grounder)]


def _quartiles(values: list[float]) -> dict | None:
    if not values:
        return None
    q1, median, q3 = statistics.quantiles(values, n=4) if len(values) > 1 else (values[0],) * 3
    return {"n": len(values), "q25": q1, "median": median, "q75": q3}


def h13_sensitivity(rows: list[dict], items: dict[str, dict], downscaled: set[str]) -> dict:
    """Gemma - Qwen3.8 DiDs on ZoomBench (primary grounder) under alternative controls and subsets."""
    zoom = [r for r in rows if r["benchmark"] == ZOOMBENCH and r["grounder"] == "qwen25" and r["planner"] in H13_PAIR]
    re_requested = {r["sample_id"] for r in zoom if r["condition"] in (SELECTED, FULL) and r.get("emitted_tool_call")}
    direct = {(r["planner"], r["sample_id"]): r["correct"] for r in zoom if r["condition"] == DIRECT}
    replaced = [
        {**r, "correct": direct[(r["planner"], r["sample_id"])]} if r["condition"] == FULL and r.get("emitted_tool_call") else r
        for r in zoom
    ]
    native = set(items) - downscaled
    variants = {
        "registered_selected_minus_full": (zoom, SELECTED, FULL),
        "selected_minus_direct": (zoom, SELECTED, DIRECT),
        "oracle_minus_direct": (zoom, ORACLE, DIRECT),
        "oracle_minus_full": (zoom, ORACLE, FULL),
        "selected_minus_black": (zoom, SELECTED, BLACK),
        "selected_minus_shifted": (zoom, SELECTED, SHIFTED),
        "re_requests_excluded": ([r for r in zoom if r["sample_id"] not in re_requested], SELECTED, FULL),
        "re_requested_full_replaced_by_own_direct": (replaced, SELECTED, FULL),
        "qwen38_native_items_selected_minus_full": ([r for r in zoom if r["sample_id"] in native], SELECTED, FULL),
        "qwen38_native_items_selected_minus_direct": ([r for r in zoom if r["sample_id"] in native], SELECTED, DIRECT),
    }
    return {
        name: cross_planner_did(subset, H13_PAIR, left, right, SEED + i)
        for i, (name, (subset, left, right)) in enumerate(variants.items())
    }


def qwen38_downscaled(run_root: Path, items: dict[str, dict]) -> set[str]:
    """Items whose base image Qwen3.8's server shrank by more than 5% of its area (its direct-answer audit
    records original and processed sizes; smaller changes are rounding to the patch grid)."""
    downscaled = set()
    for sample_id in items:
        (directory,) = (run_root / "request_audit").glob(f"paper_main_qwen38_{_key(sample_id)}_{DIRECT}-*")
        (response,) = directory.glob("response_*.json")
        (width, height), (processed_width, processed_height) = _read(response)["outcome"]["image_sizes"][-1]
        if processed_width * processed_height < 0.95 * width * height:
            downscaled.add(sample_id)
    return downscaled


def qwen38_resized(items: dict[str, dict], downscaled: set[str]) -> dict:
    out = {}
    for benchmark in (ZOOMBENCH, TREEBENCH):
        ids = [s for s, i in items.items() if i["benchmark"] == benchmark]
        resized = sum(s in downscaled for s in ids)
        out[benchmark] = {"n_items": len(ids), "resized": resized, "rate": resized / len(ids)}
    return out


def _normalize(text: str) -> str:
    return " ".join(text.lower().split()).strip(" .")


def label_echo(run_root: Path, lock) -> dict:
    """How often the grounder's label repeats the planner's localization query."""
    out = {}
    for planner in PLANNERS:
        for grounder in lock.grounders:
            run = planner if grounder == lock.primary_grounder else f"{planner}@{grounder}"
            labels = [
                _read(path)
                for path in sorted((run_root / MAIN / run / "localization").glob("*.json"))
            ]
            pairs = [(_normalize(r["detector_label"]), _normalize(r["localization_query"])) for r in labels if r["state"] == "success"]
            equal = sum(label == query for label, query in pairs)
            substring = sum(label != query and label in query for label, query in pairs)
            out[run] = {"n": len(pairs), "equal": equal / len(pairs), "substring_only": substring / len(pairs)}
    return out


def magnification(run_root: Path, items: dict[str, dict]) -> dict:
    """Delivered pixels per native pixel of each condition's region, absolute and relative to the full image.

    Selected and oracle regions are the padded boxes `crop_roi` uses; each zoomed tile is one quarter of
    the image through the same padding.
    """
    out = {}
    for planner in PLANNERS:
        for benchmark in (ZOOMBENCH, TREEBENCH):
            values: dict[str, list[float]] = {FULL: [], SELECTED: [], ORACLE: [], TILES: []}
            for sample_id, item in items.items():
                if item["benchmark"] != benchmark:
                    continue
                key = _key(sample_id)
                localization = _read(run_root / MAIN / planner / "localization" / f"{key}.json")
                replay_path = run_root / MAIN / planner / "replay" / key / "replay.json"
                if localization["state"] != "success" or not replay_path.exists():
                    continue
                replay = _read(replay_path)
                width, height = item["image_size"]
                image = SimpleNamespace(size=(width, height))
                evidence_w, evidence_h = replay["images"][FULL][0]["size"]
                full_scale = min(evidence_w / width, evidence_h / height)

                def side(box: Sequence[float]) -> int:
                    x1, y1, x2, y2 = get_padded_roi_bbox(image, (int(box[0]), int(box[1]), int(box[2]), int(box[3])))
                    return max(x2 - x1, y2 - y1)

                upsampling = {
                    FULL: full_scale,
                    SELECTED: min(evidence_w, evidence_h) / side(localization["bbox"]),
                    ORACLE: min(evidence_w, evidence_h) / side(replay["oracle_box"]),
                    TILES: statistics.median(
                        tile["size"][0] / side(box) for tile, box in zip(replay["images"][TILES], tile_boxes((width, height)))
                    ),
                }
                for condition, scale in upsampling.items():
                    values[condition].append(scale)
            out[f"{planner}/{benchmark}"] = {
                "delivered_px_per_native_px": {c: _quartiles(v) for c, v in values.items()},
                "relative_to_full_image": {c: _quartiles([x / f for x, f in zip(v, values[FULL])]) for c, v in values.items() if c != FULL},
            }
    return out


def complete_case(rows: list[dict]) -> dict:
    """Each registered contrast over items where both conditions parsed (no re-request, no cut-off answer)."""
    out = {}
    for planner in PLANNERS:
        for benchmark in (ZOOMBENCH, TREEBENCH):
            cell = _cell(rows, planner, benchmark)
            parsed = {(r["sample_id"], r["condition"]) for r in cell if r["parse_ok"]}
            contrasts = {}
            for i, (left, right) in enumerate(pair for pairs in FAMILIES.values() for pair in pairs):
                both = {s for s, c in parsed if c == left} & {s for s, c in parsed if c == right}
                subset = [r for r in cell if r["sample_id"] in both and r["condition"] in (left, right)]
                contrasts[f"{left}-{right}"] = _maybe_contrast(subset, left, right, SEED + 100 + i)
            out[f"{planner}/{benchmark}"] = contrasts
    return out


def by_answer_format(rows: list[dict]) -> dict:
    """ZoomBench multiple-choice vs counting, primary grounder."""
    out = {}
    for planner in PLANNERS:
        cell = _cell(rows, planner, ZOOMBENCH)
        for stratum in sorted({r["stratum"] for r in cell}):
            subset = [r for r in cell if r["stratum"] == stratum]
            out[f"{planner}/{stratum}"] = {
                f"{left}-{right}": _maybe_contrast(subset, left, right, SEED + 200 + i)
                for i, (left, right) in enumerate(((SELECTED, FULL), (SELECTED, DIRECT), (ORACLE, FULL), (SELECTED, TILES)))
            }
    return out


def geometry(run_root: Path, lock) -> dict:
    """Shifted-crop fallbacks and letterboxing, and how often the second grounder's crop size differs."""
    out = {}
    for planner in PLANNERS:
        for grounder in lock.grounders:
            run = planner if grounder == lock.primary_grounder else f"{planner}@{grounder}"
            replays = [_read(p) for p in sorted((run_root / MAIN / run / "replay").glob("*/replay.json"))]
            out[run] = {
                "n_replays": len(replays),
                "shift_from_other_image": sum(r.get("shift_fallback_from") is not None for r in replays),
                "shift_letterboxed": sum(bool(r.get("shift_letterboxed")) for r in replays),
                "oracle_letterboxed": sum(bool(r.get("oracle_letterboxed")) for r in replays),
            }
        primary = {p.parent.name: _read(p)["images"][SELECTED][0]["size"] for p in (run_root / MAIN / planner / "replay").glob("*/replay.json")}
        for grounder in (g for g in lock.grounders if g != lock.primary_grounder):
            second = {p.parent.name: _read(p)["images"][SELECTED][0]["size"] for p in (run_root / MAIN / f"{planner}@{grounder}" / "replay").glob("*/replay.json")}
            shared = primary.keys() & second.keys()
            out[f"{planner}@{grounder}"]["selected_size_differs_from_primary"] = sum(primary[k] != second[k] for k in shared) / len(shared)
    return out


def finish_reasons(rows: list[dict]) -> dict:
    out = {}
    for planner in PLANNERS:
        for benchmark in (ZOOMBENCH, TREEBENCH):
            counts: dict[str, Counter] = {}
            for r in _cell(rows, planner, benchmark):
                counts.setdefault(r["condition"], Counter()).update(o.get("finish_reason") for o in r.get("outcomes", []))
            out[f"{planner}/{benchmark}"] = {c: dict(v) for c, v in sorted(counts.items())}
    return out


def outage_sensitivity(before: dict, after: dict) -> dict:
    """Registered decisions and contrasts with the 13 outage calls scored incorrect (before) vs re-run (after)."""
    changes = []
    for name, cell in after["cells"].items():
        old = before["cells"][name]
        for hypothesis, decision in cell["decisions"].items():
            if old["decisions"][hypothesis] != decision:
                changes.append({"cell": name, "hypothesis": hypothesis, "outages_incorrect": old["decisions"][hypothesis], "re_run": decision})
    return {"decision_changes": changes, "h13": {"outages_incorrect": before["H13"]["decision"], "re_run": after["H13"]["decision"]}}


def supplement(lock, run_root: Path) -> dict:
    rows = collect_results(lock, run_root)
    if rows is None:
        raise SystemExit("Study 2 is not terminal")
    items = {i["sample_id"]: i for i in lock.manifest}
    downscaled = qwen38_downscaled(run_root, items)
    return {
        "schema": "aidan_vision.paper_audit_supplement.v1",
        "preregistered": False,
        "seed": SEED,
        "h13_sensitivity": h13_sensitivity(rows, items, downscaled),
        "qwen38_resized_images": qwen38_resized(items, downscaled),
        "label_echo": label_echo(run_root, lock),
        "magnification_vs_full": magnification(run_root, items),
        "complete_case": complete_case(rows),
        "zoombench_by_answer_format": by_answer_format(rows),
        "geometry": geometry(run_root, lock),
        "finish_reasons": finish_reasons(rows),
        "outage_sensitivity": outage_sensitivity(
            json.loads((run_root / "analysis_before_outage_reruns.json").read_text()),
            json.loads((run_root / "analysis.json").read_text()),
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Study 2 post-hoc supplement (2026-11-11 review)")
    parser.add_argument("--lock-dir", required=True, type=Path)
    parser.add_argument("--lock-digest", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    result = supplement(load_lock(args.lock_dir, args.lock_digest), args.output_dir)
    atomic_write_json(args.output_dir / "supplement.json", result)
    print(f"supplement written to {args.output_dir / 'supplement.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
