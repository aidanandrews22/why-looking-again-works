"""Deterministic summaries and paired analysis for the locked visual probe."""

from __future__ import annotations

import random

BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20260803
CONTRASTS = (
    ("iterative_roi_crop_only", "direct"),
    ("iterative_roi_crop_only", "single_roi_crop_only"),
    ("iterative_roi_full_tool", "iterative_roi_crop_only"),
)
DATASET_GROUPS = (None, "vstar", "cv-bench")


def summarize_results(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0, "accuracy": None, "parse_rate": None}
    return {
        "n": len(rows),
        "accuracy": sum(bool(row["correct"]) for row in rows) / len(rows),
        "parse_rate": sum(bool(row["parse_ok"]) for row in rows) / len(rows),
    }


def _percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def paired_contrast(
    rows: list[dict],
    *,
    left: str,
    right: str,
    dataset: str | None = None,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    if resamples <= 0:
        raise ValueError("resamples must be positive")

    selected: dict[tuple[str, str], bool] = {}
    for row in rows:
        if dataset is not None and row["dataset"] != dataset:
            continue
        condition = row["condition"]
        if condition not in (left, right):
            continue
        key = (row["sample_id"], condition)
        if key in selected:
            raise ValueError(f"duplicate result row for {key!r}")
        selected[key] = bool(row["correct"])

    left_by_sample = {
        sample_id: correct
        for (sample_id, condition), correct in selected.items()
        if condition == left
    }
    right_by_sample = {
        sample_id: correct
        for (sample_id, condition), correct in selected.items()
        if condition == right
    }
    paired_ids = sorted(left_by_sample.keys() & right_by_sample.keys())
    if not paired_ids:
        raise ValueError(
            f"no paired rows for left={left!r}, right={right!r}, dataset={dataset!r}"
        )

    differences = [
        float(left_by_sample[sample_id]) - float(right_by_sample[sample_id])
        for sample_id in paired_ids
    ]
    rng = random.Random(seed)
    draws = [
        sum(rng.choice(differences) for _ in differences) / len(differences)
        for _ in range(resamples)
    ]
    return {
        "left": left,
        "right": right,
        "dataset": dataset,
        "n_pairs": len(differences),
        "difference": sum(differences) / len(differences),
        "ci95": [_percentile(draws, 0.025), _percentile(draws, 0.975)],
        "resamples": resamples,
        "seed": seed,
    }


def analyze_complete_probe(rows: list[dict]) -> dict:
    conditions = sorted({row["condition"] for row in rows})
    datasets = sorted({row["dataset"] for row in rows})
    condition_summaries = {
        "overall": {
            condition: summarize_results(
                [row for row in rows if row["condition"] == condition]
            )
            for condition in conditions
        },
        "by_dataset": {
            dataset: {
                condition: summarize_results(
                    [
                        row
                        for row in rows
                        if row["dataset"] == dataset
                        and row["condition"] == condition
                    ]
                )
                for condition in conditions
            }
            for dataset in datasets
        },
    }
    contrasts = [
        paired_contrast(
            rows,
            left=left,
            right=right,
            dataset=dataset,
            resamples=BOOTSTRAP_RESAMPLES,
            seed=BOOTSTRAP_SEED + contrast_index * 10 + dataset_index,
        )
        for contrast_index, (left, right) in enumerate(CONTRASTS)
        for dataset_index, dataset in enumerate(DATASET_GROUPS)
    ]
    return {
        "condition_summaries": condition_summaries,
        "contrasts": contrasts,
    }
