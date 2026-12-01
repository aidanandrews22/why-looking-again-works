"""Registered analysis for the frozen-replay test.

Contrasts, multiplicity families, and decision rules follow
TEMP-context-visual-reasoning-prereg/pre-registration-frozen-replay.md §4-5 and its
2026-10-25 black-crop amendment.
"""

from __future__ import annotations

import math
import random

from .probe_analysis import _percentile, paired_contrast, summarize_results

BOOTSTRAP_SEED = 20260812
BOOTSTRAP_RESAMPLES = 10_000
SUPPORT_DELTA = 0.05
MATCH_DELTA = 0.03
ALPHA = 0.05

SELECTED = "selected_crop_replay"
FULL = "full_image_replay"
SHIFTED = "shifted_crop_replay"
BLACK = "black_crop_replay"
DIRECT = "direct_one_turn"
CONDITIONS = (SELECTED, FULL, SHIFTED, BLACK, DIRECT)
STRATA = ("primary", "secondary")

FAMILIES: dict[str, tuple[tuple[str, str], ...]] = {
    "primary": ((SELECTED, FULL), (SELECTED, SHIFTED)),
    "null_replication": ((SELECTED, DIRECT), (FULL, DIRECT), (SHIFTED, DIRECT)),
    "black_crop": ((SELECTED, BLACK), (BLACK, DIRECT)),
}


def exact_mcnemar(left_only: int, right_only: int) -> float:
    """Two-sided exact McNemar p-value from discordant-pair counts."""
    n = left_only + right_only
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(left_only, right_only) + 1))
    return min(1.0, 2 * tail / 2**n)


def holm(p_values: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, returned in input order."""
    order = sorted(range(len(p_values)), key=p_values.__getitem__)
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def _correct_by_sample(rows: list[dict], condition: str) -> dict[str, bool]:
    return {row["sample_id"]: bool(row["correct"]) for row in rows if row["condition"] == condition}


def _contrast(rows: list[dict], left: str, right: str, seed: int) -> dict:
    tagged = [{**row, "dataset": "vstar"} for row in rows]
    result = paired_contrast(
        tagged, left=left, right=right, resamples=BOOTSTRAP_RESAMPLES, seed=seed
    )
    left_correct, right_correct = _correct_by_sample(rows, left), _correct_by_sample(rows, right)
    paired = left_correct.keys() & right_correct.keys()
    left_only = sum(left_correct[s] and not right_correct[s] for s in paired)
    right_only = sum(right_correct[s] and not left_correct[s] for s in paired)
    del result["dataset"]
    return {
        **result,
        "left_only": left_only,
        "right_only": right_only,
        "p_exact": exact_mcnemar(left_only, right_only),
    }


def family_contrasts(rows: list[dict], stratum: str) -> dict[str, list[dict]]:
    """All registered contrasts for one stratum, Holm-adjusted within each family."""
    selected = [row for row in rows if row["stratum"] == stratum]
    out: dict[str, list[dict]] = {}
    for family_index, (family, pairs) in enumerate(FAMILIES.items()):
        contrasts = [
            {
                "family": family,
                "stratum": stratum,
                **_contrast(
                    selected,
                    left,
                    right,
                    BOOTSTRAP_SEED + 100 * family_index + 10 * pair_index + STRATA.index(stratum),
                ),
            }
            for pair_index, (left, right) in enumerate(pairs)
        ]
        for contrast, adjusted in zip(contrasts, holm([c["p_exact"] for c in contrasts])):
            contrast["p_holm"] = adjusted
        out[family] = contrasts
    return out


def _meets_support(contrast: dict) -> bool:
    return (
        contrast["difference"] >= SUPPORT_DELTA
        and contrast["ci95"][0] > 0
        and contrast["p_holm"] < ALPHA
    )


def _matched(contrast: dict) -> bool:
    return (
        abs(contrast["difference"]) <= MATCH_DELTA
        and contrast["ci95"][0] <= 0 <= contrast["ci95"][1]
    )


def decide(primary: list[dict], null_replication: list[dict]) -> dict[str, str]:
    """H6a/H6b/H6c verdicts from the primary-stratum families (pre-registration §5)."""
    if all(_meets_support(c) for c in primary):
        h6a = "supported"
    elif any(c["difference"] <= 0 and c["ci95"][1] <= 0 for c in primary):
        h6a = "falsified"
    else:
        h6a = "inconclusive"

    null_by_left = {c["left"]: c for c in null_replication}
    if h6a == "supported":
        h6b = "falsified"
    elif any(_matched(c) and _meets_support(null_by_left[c["right"]]) for c in primary):
        h6b = "supported"
    else:
        h6b = "inconclusive"

    if any(_meets_support(c) for c in null_replication):
        h6c = "falsified"
    elif all(_matched(c) for c in null_replication) and not any(_meets_support(c) for c in primary):
        h6c = "supported"
    else:
        h6c = "inconclusive"
    return {"H6a": h6a, "H6b": h6b, "H6c": h6c}


def difference_in_differences(rows: list[dict], left: str, right: str, seed: int) -> dict:
    """Primary-minus-secondary contrast difference with a category-stratified bootstrap."""
    diffs: dict[str, list[float]] = {}
    for stratum in STRATA:
        stratum_rows = [row for row in rows if row["stratum"] == stratum]
        left_correct, right_correct = (
            _correct_by_sample(stratum_rows, left),
            _correct_by_sample(stratum_rows, right),
        )
        diffs[stratum] = [
            float(left_correct[s]) - float(right_correct[s])
            for s in sorted(left_correct.keys() & right_correct.keys())
        ]
    rng = random.Random(seed)
    draws = [
        sum(rng.choice(diffs["primary"]) for _ in diffs["primary"]) / len(diffs["primary"])
        - sum(rng.choice(diffs["secondary"]) for _ in diffs["secondary"]) / len(diffs["secondary"])
        for _ in range(BOOTSTRAP_RESAMPLES)
    ]
    point = sum(diffs["primary"]) / len(diffs["primary"]) - sum(diffs["secondary"]) / len(
        diffs["secondary"]
    )
    return {
        "left": left,
        "right": right,
        "difference_in_differences": point,
        "ci95": [_percentile(draws, 0.025), _percentile(draws, 0.975)],
        "seed": seed,
    }


def analyze_frozen_replay(rows: list[dict]) -> dict:
    """Full registered analysis over intention-to-treat result rows (smoke rows excluded)."""
    rows = [row for row in rows if row["stratum"] in STRATA]
    contrasts = {stratum: family_contrasts(rows, stratum) for stratum in STRATA}
    return {
        "schema": "aidan_vision.frozen_replay_analysis.v1",
        "summaries": {
            stratum: {
                condition: summarize_results(
                    [r for r in rows if r["stratum"] == stratum and r["condition"] == condition]
                )
                for condition in CONDITIONS
            }
            for stratum in STRATA
        },
        "contrasts": contrasts,
        "decisions": decide(
            contrasts["primary"]["primary"], contrasts["primary"]["null_replication"]
        ),
        "difference_in_differences": [
            difference_in_differences(rows, left, right, BOOTSTRAP_SEED + 1000 + index)
            for index, (left, right) in enumerate(FAMILIES["primary"])
        ],
        "failure_rates": {
            condition: sum(bool(r.get("failure")) for r in rows if r["condition"] == condition)
            / max(1, sum(r["condition"] == condition for r in rows))
            for condition in CONDITIONS
        },
    }
