"""Registered analysis for Study 2, the paper-scale audit.

Families, thresholds and descriptive analyses follow
TEMP-context-visual-reasoning-prereg/pre-registration-paper-audit.md §2 and §5. Every family is
Holm-corrected within one planner x benchmark x grounder cell.
"""

from __future__ import annotations

import itertools
import random
from collections import defaultdict

from .frozen_replay_analysis import (
    BOOTSTRAP_RESAMPLES,
    _contrast,
    _matched,
    _meets_support,
    holm,
)
from .probe_analysis import _percentile, summarize_results

BOOTSTRAP_SEED = 20261105
IOU_MISS = 0.1

SELECTED = "selected_crop"
FULL = "full_image"
SHIFTED = "shifted_crop"
BLACK = "black_crop"
TILES = "zoomed_tiles"
ORACLE = "oracle_crop"
SCAFFOLD = "scaffold_only"
LABEL = "label_only"
BBOX = "bbox_only"
DIRECT = "direct_one_turn"
SC3 = "direct_sc3"
SCAFFOLD_CROP = "scaffold_plus_crop"
E2E = "end_to_end_single"
GROUNDER = "grounder_alone"

IMAGE_CONDITIONS = (SELECTED, FULL, SHIFTED, BLACK, TILES, ORACLE)
TEXT_CONDITIONS = (SCAFFOLD, LABEL, BBOX)
REPLAY_CONDITIONS = IMAGE_CONDITIONS + TEXT_CONDITIONS
CORE_CONDITIONS = REPLAY_CONDITIONS + (DIRECT, SC3)
SUBSET_CONDITIONS = (SCAFFOLD_CROP, E2E)
# Conditions whose evidence depends on the grounder's box; a second grounder re-runs only these.
GROUNDED_CONDITIONS = (SELECTED, SHIFTED, LABEL, BBOX)
PLANNER_CONDITIONS = CORE_CONDITIONS + SUBSET_CONDITIONS

ZOOMBENCH = "zoombench"
TREEBENCH = "treebench"
SINGLE_BOX = "single_box"
MULTI_BOX = "multi_box"

FAMILIES: dict[str, tuple[tuple[str, str], ...]] = {
    "H7": ((SELECTED, FULL), (SELECTED, SHIFTED), (SELECTED, BLACK)),
    "H8": ((SCAFFOLD, DIRECT), (SELECTED, SCAFFOLD)),
    "H9": ((LABEL, DIRECT), (BBOX, DIRECT)),
    "H10": ((SELECTED, TILES),),
    "H11": ((ORACLE, SELECTED),),
}


def _maybe_contrast(rows: list[dict], left: str, right: str, seed: int) -> dict | None:
    """Study 1's paired contrast, or None when no item has both conditions."""
    lefts = {r["sample_id"] for r in rows if r["condition"] == left}
    rights = {r["sample_id"] for r in rows if r["condition"] == right}
    return _contrast(rows, left, right, seed) if lefts & rights else None


def _family(rows: list[dict], name: str, seed: int) -> list[dict | None]:
    contrasts = []
    for index, (left, right) in enumerate(FAMILIES[name]):
        # H9's label contrast is registered within the leakage stratum only.
        scoped = [r for r in rows if r["label_leaks_gold"]] if (name, left) == ("H9", LABEL) else rows
        contrast = _maybe_contrast(scoped, left, right, seed + index)
        contrasts.append({"family": name, **contrast} if contrast else None)
    present = [c for c in contrasts if c]
    for contrast, adjusted in zip(present, holm([c["p_exact"] for c in present])):
        contrast["p_holm"] = adjusted
    return contrasts


def _supported(contrast: dict | None) -> bool:
    return contrast is not None and _meets_support(contrast)


def _equivalent(contrast: dict | None) -> bool:
    return contrast is not None and _matched(contrast)


def _paired_differences(rows: list[dict], left: str, right: str) -> list[float]:
    correct = {(r["sample_id"], r["condition"]): bool(r["correct"]) for r in rows}
    ids = sorted({s for s, c in correct if c == left} & {s for s, c in correct if c == right})
    return [float(correct[(s, left)]) - float(correct[(s, right)]) for s in ids]


def difference_in_differences(
    rows: list[dict], left: str, right: str, strata: tuple[str, str], seed: int, field: str = "stratum"
) -> dict | None:
    """(left - right) in strata[0] minus the same in strata[1], stratified bootstrap CI.

    None when either stratum has no paired items.
    """
    first, second = (
        _paired_differences([r for r in rows if r.get(field) == s], left, right) for s in strata
    )
    if not first or not second:
        return None
    rng = random.Random(seed)
    draws = [
        sum(rng.choices(first, k=len(first))) / len(first)
        - sum(rng.choices(second, k=len(second))) / len(second)
        for _ in range(BOOTSTRAP_RESAMPLES)
    ]
    return {
        "left": left,
        "right": right,
        "strata": list(strata),
        "difference_in_differences": sum(first) / len(first) - sum(second) / len(second),
        "ci95": [_percentile(draws, 0.025), _percentile(draws, 0.975)],
        "seed": seed,
    }


def _verdict(supported: bool, falsified: bool) -> str:
    return "supported" if supported else ("falsified" if falsified else "inconclusive")


def decide(
    families: dict[str, list[dict | None]], label_outside: dict | None, oracle_by_iou: dict | None
) -> dict[str, str]:
    """Verdicts from the §2 thresholds; H12 is decided separately on TreeBench.

    H9 and H11 falsification rules come from the 2026-11-01 prereg revision.
    """
    h7 = families["H7"]
    if all(_supported(c) for c in h7):
        h7_verdict = "supported"
    elif any(c and c["difference"] <= 0 and c["ci95"][1] <= 0 for c in h7):
        h7_verdict = "falsified"
    else:
        h7_verdict = "inconclusive"
    scaffold_direct, selected_scaffold = families["H8"]
    label_direct = families["H9"][0]
    (tiles,) = families["H10"]
    (oracle,) = families["H11"]
    return {
        "H7": h7_verdict,
        # H8 falsified: the scaffold recovers the gain over direct, or matches the selected crop.
        "H8": _verdict(
            _equivalent(scaffold_direct) and _supported(selected_scaffold),
            _supported(scaffold_direct) or _equivalent(selected_scaffold),
        ),
        "H9": _verdict(_supported(label_direct) and _equivalent(label_outside), _equivalent(label_direct)),
        "H10": _verdict(_supported(tiles), _equivalent(tiles)),
        # H11 also needs the oracle gain to concentrate on items whose selected box misses GT.
        "H11": _verdict(
            _supported(oracle) and oracle_by_iou is not None and oracle_by_iou["ci95"][0] > 0,
            _equivalent(oracle),
        ),
    }


def _summaries(rows: list[dict], conditions: tuple[str, ...]) -> dict:
    out = {}
    for condition in conditions:
        selected = [r for r in rows if r["condition"] == condition]
        parsed = [r for r in selected if r["parse_ok"]]
        out[condition] = {
            **summarize_results(selected),
            "accuracy_given_parse": summarize_results(parsed)["accuracy"],
            "tool_call_instead_of_answer": sum(bool(r.get("emitted_tool_call")) for r in selected),
            "failures": sum(bool(r.get("failure")) for r in selected),
            "mean_seconds": sum(r.get("planner_seconds", r.get("seconds", 0.0)) for r in selected)
            / max(1, len(selected)),
            "usd": sum(r.get("usd", 0.0) for r in selected),
        }
    return out


def _quantiles(values: list[float]) -> dict | None:
    if not values:
        return None
    return {f"q{int(q * 100)}": _percentile(values, q) for q in (0.1, 0.25, 0.5, 0.75, 0.9)}


def analyze_cell(rows: list[dict], seed: int) -> dict:
    """All registered and descriptive results for one planner x benchmark cell."""
    families = {name: _family(rows, name, seed + 10 * i) for i, name in enumerate(FAMILIES)}
    label_outside = _maybe_contrast([r for r in rows if not r["label_leaks_gold"]], LABEL, DIRECT, seed + 90)
    selected_rows = [r for r in rows if r["condition"] == SELECTED]
    ious = [r["selected_gt_iou"] for r in selected_rows if r.get("selected_gt_iou") is not None]
    subset = {r["sample_id"] for r in rows if r["condition"] in SUBSET_CONDITIONS}
    subset_rows = [r for r in rows if r["sample_id"] in subset]
    by_format: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_format[row["answer_format"]].append(row)
    # Items whose localization failed have no IoU and sit in neither stratum.
    hit = [r for r in rows if r.get("selected_gt_iou") is not None and r["selected_gt_iou"] >= IOU_MISS]
    miss = [r for r in rows if r.get("selected_gt_iou") is not None and r["selected_gt_iou"] < IOU_MISS]
    oracle_by_iou = difference_in_differences(
        [{**r, "iou_stratum": "miss"} for r in miss] + [{**r, "iou_stratum": "hit"} for r in hit],
        ORACLE,
        SELECTED,
        ("miss", "hit"),
        seed + 97,
        field="iou_stratum",
    )
    return {
        "n_items": len({r["sample_id"] for r in rows}),
        "summaries": _summaries(rows, PLANNER_CONDITIONS + (GROUNDER,)),
        "summaries_by_answer_format": {
            fmt: _summaries(fmt_rows, PLANNER_CONDITIONS) for fmt, fmt_rows in sorted(by_format.items())
        },
        "families": families,
        "decisions": decide(families, label_outside, oracle_by_iou),
        "H11_iou_difference_in_differences": oracle_by_iou,
        "descriptive": {
            "label_direct_outside_leakage_stratum": label_outside,
            "label_leakage_rate": sum(r["label_leaks_gold"] for r in selected_rows) / max(1, len(selected_rows)),
            "selected_gt_iou_quantiles": _quantiles(ious),
            "oracle_minus_selected_by_iou": {
                f"iou_lt_{IOU_MISS}": _maybe_contrast(miss, ORACLE, SELECTED, seed + 91),
                f"iou_ge_{IOU_MISS}": _maybe_contrast(hit, ORACLE, SELECTED, seed + 92),
            },
            "grounder_pass_through": _maybe_contrast(rows, SELECTED, GROUNDER, seed + 93),
            "equal_budget_selected_vs_sc3": _maybe_contrast(rows, SELECTED, SC3, seed + 94),
            "subset_drift": {
                "end_to_end_minus_selected": _maybe_contrast(subset_rows, E2E, SELECTED, seed + 95),
                "scaffold_plus_crop_minus_selected": _maybe_contrast(
                    subset_rows, SCAFFOLD_CROP, SELECTED, seed + 96
                ),
            },
        },
    }


def cross_planner_did(rows: list[dict], planners: tuple[str, str], left: str, right: str, seed: int) -> dict | None:
    """(left - right) for planners[0] minus the same for planners[1], over items both planners have.

    Items are paired across planners, so the bootstrap resamples per-item differences. None
    when no item has all four rows.
    """
    correct = {(r["planner"], r["sample_id"], r["condition"]): float(r["correct"]) for r in rows}
    keys = [(p, c) for p in planners for c in (left, right)]
    ids = sorted(set.intersection(*({s for q, s, c in correct if (q, c) == key} for key in keys)))
    if not ids:
        return None
    first, second = planners
    per_item = [
        correct[(first, s, left)] - correct[(first, s, right)] - correct[(second, s, left)] + correct[(second, s, right)]
        for s in ids
    ]
    rng = random.Random(seed)
    draws = [sum(rng.choices(per_item, k=len(per_item))) / len(per_item) for _ in range(BOOTSTRAP_RESAMPLES)]
    return {
        "planners": list(planners),
        "left": left,
        "right": right,
        "n_items": len(ids),
        "difference_in_differences": sum(per_item) / len(per_item),
        "ci95": [_percentile(draws, 0.025), _percentile(draws, 0.975)],
        "seed": seed,
    }


def decide_h13(did: dict | None) -> str:
    """Supported: >= 5 points with CI lower bound > 0. Falsified: within +/-3 with the CI spanning 0,
    or CI upper bound < 0 (the high-budget planner gains more). Inconclusive otherwise."""
    if did is None:
        return "inconclusive"
    estimate, (low, high) = did["difference_in_differences"], did["ci95"]
    if estimate >= 0.05 and low > 0:
        return "supported"
    if (abs(estimate) <= 0.03 and low <= 0 <= high) or high < 0:
        return "falsified"
    return "inconclusive"


def analyze_paper_audit(rows: list[dict], visual_budget_contrast: tuple[str, str] | None = None) -> dict:
    """Intention-to-treat analysis over every planner x benchmark x grounder cell (smoke rows excluded).

    `grounder_alone` rows carry planner None and are joined into the cells of their grounder.
    H13 compares the two named planners (low budget first) on the first grounder's ZoomBench rows.
    """
    planner_rows = [r for r in rows if r["condition"] != GROUNDER]
    grounder_rows = [r for r in rows if r["condition"] == GROUNDER]
    planners = sorted({r["planner"] for r in planner_rows})
    grounders = list(dict.fromkeys(r["grounder"] for r in planner_rows))
    cells: dict[str, dict] = {}
    for (p_index, planner), (b_index, benchmark), (g_index, grounder) in itertools.product(
        enumerate(planners), enumerate((ZOOMBENCH, TREEBENCH)), enumerate(grounders)
    ):
        cell = [r for r in planner_rows if (r["planner"], r["benchmark"], r["grounder"]) == (planner, benchmark, grounder)]
        if not cell:
            continue
        leaks = {r["sample_id"]: r["label_leaks_gold"] for r in cell}
        iou = {r["sample_id"]: r.get("selected_gt_iou") for r in cell}
        cell += [
            {**r, "label_leaks_gold": leaks.get(r["sample_id"], False), "selected_gt_iou": iou.get(r["sample_id"])}
            for r in grounder_rows
            if (r["benchmark"], r["grounder"]) == (benchmark, grounder)
        ]
        seed = BOOTSTRAP_SEED + 10_000 * g_index + 1000 * p_index + 100 * b_index
        result = analyze_cell(cell, seed)
        if benchmark == TREEBENCH:
            did = difference_in_differences(cell, SELECTED, FULL, (SINGLE_BOX, MULTI_BOX), seed + 99)
            result["H12"] = did
            result["decisions"]["H12"] = "supported" if did and did["ci95"][0] > 0 else "not_supported"
        cells[f"{planner}/{benchmark}/{grounder}"] = result
    h13 = None
    if visual_budget_contrast is not None and grounders:
        primary = [r for r in planner_rows if r["grounder"] == grounders[0]]
        by_benchmark = {b: [r for r in primary if r["benchmark"] == b] for b in (ZOOMBENCH, TREEBENCH)}
        estimand = cross_planner_did(by_benchmark[ZOOMBENCH], visual_budget_contrast, SELECTED, FULL, BOOTSTRAP_SEED + 7)
        h13 = {
            "estimand": estimand,
            "decision": decide_h13(estimand),
            "descriptive": {
                "zoombench_oracle_minus_full": cross_planner_did(
                    by_benchmark[ZOOMBENCH], visual_budget_contrast, ORACLE, FULL, BOOTSTRAP_SEED + 8
                ),
                "treebench_selected_minus_full": cross_planner_did(
                    by_benchmark[TREEBENCH], visual_budget_contrast, SELECTED, FULL, BOOTSTRAP_SEED + 9
                ),
            },
        }
    return {
        "schema": "aidan_vision.paper_audit_analysis.v2",
        "cells": cells,
        "H13": h13,
        "grounder_alone": {
            f"{benchmark}/{grounder}": summarize_results(
                [r for r in grounder_rows if (r["benchmark"], r["grounder"]) == (benchmark, grounder)]
            )
            for benchmark in (ZOOMBENCH, TREEBENCH)
            for grounder in dict.fromkeys(r["grounder"] for r in grounder_rows)
        },
    }
