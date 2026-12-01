"""Registered analysis for Study 3 Part A (pre-registration-mechanism.md §4 and §6).

Kept out of mechanism_audit.py, whose hash the running arms check. Every contrast is paired over
items within one arm (planner x budget); arms without their own anchors take `full_image`,
`oracle_crop` and `direct_one_turn` from their Study 2 history planner, so the analysis reads Study 2
accuracies and refuses to run before Study 2's own analysis exists.
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path
from typing import Sequence

from .frozen_replay_analysis import BOOTSTRAP_RESAMPLES, _matched, _meets_support, holm
from .mechanism_audit import (
    BOXED,
    CROP_LOWRES,
    DISTRACTORS,
    DISTRACTORS_BOXED,
    MASKED,
    MASKED_BLUR,
    NEW_CONDITIONS,
    Lock,
    load_lock,
)
from .paper_audit import MAIN, _key, _read
from .paper_audit_analysis import (
    DIRECT,
    FULL,
    ORACLE,
    _maybe_contrast,
    _quantiles,
    _summaries,
    cross_planner_did,
)
from .probe_analysis import _percentile
from .probe_run import atomic_write_json

BOOTSTRAP_SEED = 20261112
SUPPORT, EQUIVALENCE = 0.05, 0.03
PRIMARY_LOW, PRIMARY_HIGH = "gemma", "gemma1120"
CONDITIONS = (FULL, ORACLE, DIRECT, *NEW_CONDITIONS)

# Holm family per arm (§6): H14, H15, H15 companion, H16, H16 companion, H17.
FAMILY: dict[str, tuple[str, str]] = {
    "H14": (ORACLE, CROP_LOWRES),
    "H15": (MASKED, BOXED),
    "H15_companion": (ORACLE, DISTRACTORS_BOXED),
    "H16": (BOXED, FULL),
    "H16_companion": (DISTRACTORS_BOXED, DISTRACTORS),
    "H17": (CROP_LOWRES, MASKED),
}
GAP = (ORACLE, FULL)
# Sequential decomposition (§4): each share is a paired contrast; ordering A telescopes to GAP.
ORDERING_A: dict[str, tuple[str, str]] = {
    "pointer": (BOXED, FULL),
    "clutter": (MASKED, BOXED),
    "compaction": (CROP_LOWRES, MASKED),
    "information": (ORACLE, CROP_LOWRES),
    "resolution": (ORACLE, MASKED),
}
ORDERING_B: dict[str, tuple[str, str]] = {
    "resolution": (DISTRACTORS, FULL),
    "pointer": (DISTRACTORS_BOXED, DISTRACTORS),
    "clutter": (ORACLE, DISTRACTORS_BOXED),
}
SHARED_FACTORS = ("pointer", "clutter", "resolution")

# Pixels each arm's encoder receives at most, for the information gap rho (§6). Gemma: soft tokens x
# (16-px patch x 3 pool)^2; Qwen3.8: the server's max_pixels; Luna: max_image_patches x 32^2. An
# approximation of each processor's resize (rounding to its patch grid is ignored).
ENCODER_PIXELS: dict[str, int] = {
    "gemma": 280 * 48**2,
    "gemma1120": 1120 * 48**2,
    "qwen38": 2048**2,
    "luna": 30000 * 32**2,
}
RHO_BINS: tuple[tuple[str, float, float], ...] = (("lt2", 0.0, 2.0), ("2to8", 2.0, 8.0), ("gt8", 8.0, math.inf))


def collect_results(lock: Lock, run_root: Path) -> list[dict] | None:
    """Every arm's main-phase rows, anchors included, with `planner` set to the arm; None until all are
    terminal or before Study 2's analysis exists."""
    study2_root = Path(lock.plan["study2"]["run_root"])
    if not (study2_root / "analysis.json").exists():
        return None
    rows: list[dict] = []
    for arm, spec in lock.plan["arms"].items():
        anchor_root = Path(run_root) / MAIN / arm if FULL in spec["conditions"] else study2_root / MAIN / spec["history_from"]
        for item in lock.manifest:
            key = _key(item["sample_id"])
            paths = [Path(run_root) / MAIN / arm / "results" / key / f"{c}.json" for c in spec["conditions"]]
            paths += [anchor_root / "results" / key / f"{c}.json" for c in (FULL, ORACLE, DIRECT) if c not in spec["conditions"]]
            if not all(p.exists() for p in paths):
                return None
            rows += [{**_read(p), "planner": arm} for p in paths]
    return rows


def combination(rows: list[dict], weights: dict[str, float], seed: int) -> dict | None:
    """Mean over items of sum(weight x correct), with a paired percentile bootstrap CI; None without items."""
    correct = {(r["sample_id"], r["condition"]): float(r["correct"]) for r in rows}
    ids = sorted(set.intersection(*({s for s, c in correct if c == condition} for condition in weights)))
    if not ids:
        return None
    per_item = [sum(w * correct[(s, c)] for c, w in weights.items()) for s in ids]
    rng = random.Random(seed)
    draws = [sum(rng.choices(per_item, k=len(per_item))) / len(per_item) for _ in range(BOOTSTRAP_RESAMPLES)]
    return {
        "weights": weights,
        "n_items": len(ids),
        "estimate": sum(per_item) / len(per_item),
        "ci95": [_percentile(draws, 0.025), _percentile(draws, 0.975)],
        "seed": seed,
    }


def _difference_of_contrasts(rows: list[dict], first: tuple[str, str], second: tuple[str, str], seed: int) -> dict | None:
    weights: dict[str, float] = {}
    for (left, right), sign in ((first, 1.0), (second, -1.0)):
        weights[left] = weights.get(left, 0.0) + sign
        weights[right] = weights.get(right, 0.0) - sign
    return combination(rows, weights, seed)


def contrast_verdict(name: str, contrast: dict | None) -> str:
    """§4 thresholds; H17 is two-sided, so a supported negative effect is reported as such."""
    if contrast is None:
        return "inconclusive"
    if _meets_support(contrast):
        return "supported"
    if name == "H17" and contrast["difference"] <= -SUPPORT and contrast["ci95"][1] < 0 and contrast["p_holm"] < 0.05:
        return "supported_negative"
    return "equivalent" if _matched(contrast) else "inconclusive"


def family(rows: list[dict], seed: int) -> dict[str, dict | None]:
    contrasts = {name: _maybe_contrast(rows, left, right, seed + i) for i, (name, (left, right)) in enumerate(FAMILY.items())}
    present = [c for c in contrasts.values() if c]
    for contrast, adjusted in zip(present, holm([c["p_exact"] for c in present])):
        contrast["p_holm"] = adjusted
    return contrasts


def decomposition(rows: list[dict], seed: int) -> dict:
    """Both orderings' shares, their agreement (same sign and the CI of A - B covers 0) and the
    two-ordering (partial Shapley) average."""
    shares = {
        ordering: {factor: _maybe_contrast(rows, left, right, seed + 10 * o + i) for i, (factor, (left, right)) in enumerate(pairs.items())}
        for o, (ordering, pairs) in enumerate((("A", ORDERING_A), ("B", ORDERING_B)))
    }
    agreement, average = {}, {}
    for i, factor in enumerate(SHARED_FACTORS):
        a, b = shares["A"][factor], shares["B"][factor]
        gap = _difference_of_contrasts(rows, ORDERING_A[factor], ORDERING_B[factor], seed + 50 + i)
        agreement[factor] = {
            "a_minus_b": gap,
            "agree": bool(a and b and gap and (a["difference"] > 0) == (b["difference"] > 0) and gap["ci95"][0] <= 0 <= gap["ci95"][1]),
        }
        weights: dict[str, float] = {}
        for left, right in (ORDERING_A[factor], ORDERING_B[factor]):
            weights[left] = weights.get(left, 0.0) + 0.5
            weights[right] = weights.get(right, 0.0) - 0.5
        average[factor] = combination(rows, weights, seed + 60 + i)
    return {"shares": shares, "agreement": agreement, "partial_shapley": average}


def information_gap(item: dict, evidence_size: Sequence[int], encoder_pixels: int) -> float:
    """rho = native pixels / encoder pixels on the target: 1 / (letterbox scale x encoder scale)^2."""
    width, height = item["image_size"]
    evidence_width, evidence_height = evidence_size
    letterbox = min(evidence_width / width, evidence_height / height)
    encoder = min(1.0, math.sqrt(encoder_pixels / (evidence_width * evidence_height)))
    return 1.0 / (letterbox * encoder) ** 2


def _truncation_rates(rows: list[dict]) -> dict[str, float]:
    return {
        condition: sum(any(o["finish_reason"] == "length" for o in r["outcomes"]) for r in selected) / len(selected)
        for condition in CONDITIONS
        if (selected := [r for r in rows if r["condition"] == condition])
    }


def _contrasts(rows: list[dict], seed: int) -> dict[str, dict | None]:
    pairs = {"gap": GAP, **FAMILY}
    return {name: _maybe_contrast(rows, left, right, seed + i) for i, (name, (left, right)) in enumerate(pairs.items())}


def analyze_arm(rows: list[dict], lock: Lock, arm: str, seed: int) -> dict:
    contrasts = family(rows, seed)
    gap = _maybe_contrast(rows, *GAP, seed + 9)
    geometry = lock.plan["geometry"]
    factors = [g["lowres_factor"] for g in geometry.values()]
    median_f = _percentile(factors, 0.5)
    degraded = {s for s, g in geometry.items() if g["lowres_factor"] <= median_f}
    correct = {(r["sample_id"], r["condition"]): bool(r["correct"]) for r in rows}
    rescued = {s for s, c in correct if c == ORACLE and correct[(s, ORACLE)] and correct.get((s, FULL)) is False}
    history = lock.plan["histories"][lock.plan["arms"][arm]["history_from"]]
    items = {i["sample_id"]: i for i in lock.manifest}
    # Items whose history localization failed have no evidence size and so no rho.
    rho = {
        s: information_gap(items[s], h["evidence_size"], ENCODER_PIXELS[arm]) for s, h in history.items() if h["evidence_size"]
    }
    by_rho = {
        name: [r for r in rows if r["sample_id"] in rho and low <= rho[r["sample_id"]] < high] for name, low, high in RHO_BINS
    }
    return {
        "n_items": len({r["sample_id"] for r in rows}),
        "summaries": _summaries(rows, CONDITIONS),
        "family": contrasts,
        "verdicts": {name: contrast_verdict(name, c) for name, c in contrasts.items()},
        "gap": gap,
        "component_shares": {
            name: c["difference"] / gap["difference"] if c and gap and gap["difference"] else None for name, c in contrasts.items()
        },
        "decomposition": decomposition(rows, seed + 100),
        "descriptive": {
            "masked_minus_masked_blur": _maybe_contrast(rows, MASKED, MASKED_BLUR, seed + 200),
            "crop_rescued": {
                "n_items": len(rescued),
                "rescued_fraction": {
                    c: sum(correct.get((s, c), False) for s in rescued) / len(rescued)
                    for c in NEW_CONDITIONS
                }
                if rescued
                else None,
            },
            "lowres_factor": {
                "quantiles": _quantiles(factors),
                "n_items_f_equals_1": sum(f >= 1.0 for f in factors),
                "median": median_f,
                "contrasts_f_le_median": _contrasts([r for r in rows if r["sample_id"] in degraded], seed + 300),
            },
            "truncation_rate": _truncation_rates(rows),
            "rho": {
                "encoder_pixels": ENCODER_PIXELS[arm],
                "quantiles": _quantiles(list(rho.values())),
                "bins": {
                    name: {"n_items": len({r["sample_id"] for r in selected}), "contrasts": _contrasts(selected, seed + 400 + 20 * i)}
                    for i, (name, selected) in enumerate(by_rho.items())
                },
            },
        },
    }


def _did_verdict(did: dict | None) -> str:
    """H18a: >= 5 points with CI lower bound > 0 (H13's rule without its falsification arm)."""
    if did is None:
        return "inconclusive"
    estimate, (low, high) = did["difference_in_differences"], did["ci95"]
    if estimate >= SUPPORT and low > 0:
        return "supported"
    return "falsified" if high < 0 or (abs(estimate) <= EQUIVALENCE and low <= 0 <= high) else "inconclusive"


def budget_moderation(rows: list[dict], seed: int) -> dict:
    """H18 within Gemma: [contrast]_280 - [contrast]_1120, and which component dominates at each budget."""
    arms = (PRIMARY_LOW, PRIMARY_HIGH)
    dids = {
        name: cross_planner_did(rows, arms, left, right, seed + i)
        for i, (name, (left, right)) in enumerate({"gap": GAP, **FAMILY}.items())
    }
    # H18b: clutter and pointer do not shrink with budget (DiD <= 0 or within +/-3, i.e. <= 3 points).
    h18b_dids = [dids["H15"], dids["H16"]]
    if all(d and d["difference_in_differences"] <= EQUIVALENCE for d in h18b_dids):
        h18b = "supported"
    elif any(d and d["difference_in_differences"] >= SUPPORT and d["ci95"][0] > 0 for d in h18b_dids):
        h18b = "falsified"
    else:
        h18b = "inconclusive"
    dominance = {}
    for i, arm in enumerate(arms):
        arm_rows = [r for r in rows if r["planner"] == arm]
        estimates = {n: _maybe_contrast(arm_rows, *FAMILY[n], seed + 30 + i) for n in ("H15", "H16")}
        larger = max(estimates, key=lambda n: estimates[n]["difference"] if estimates[n] else -math.inf)
        dominance[arm] = {
            "larger_of_H15_H16": larger,
            "H14_minus_larger": _difference_of_contrasts(arm_rows, FAMILY["H14"], FAMILY[larger], seed + 40 + i),
        }
    low, high = (dominance[a]["H14_minus_larger"] for a in arms)
    if low and high and low["ci95"][0] > 0 and high["ci95"][1] < 0:
        h18c = "supported"
    elif (low and low["ci95"][1] < 0) or (high and high["ci95"][0] > 0):
        h18c = "falsified"
    else:
        h18c = "inconclusive"
    direct = [{**r, "condition": f"{r['planner']}:{DIRECT}"} for r in rows if r["condition"] == DIRECT and r["planner"] in arms]
    return {
        "dids": dids,
        "decisions": {"H18a": _did_verdict(dids["gap"]), "H18b": h18b, "H18c": h18c},
        "dominance": dominance,
        "direct_1120_minus_280": _maybe_contrast(direct, f"{PRIMARY_HIGH}:{DIRECT}", f"{PRIMARY_LOW}:{DIRECT}", seed + 50),
    }


def analyze_mechanism_audit(rows: list[dict], lock: Lock) -> dict:
    arms = list(lock.plan["arms"])
    cross = [a for a in arms if a not in (PRIMARY_LOW, PRIMARY_HIGH)]
    return {
        "schema": "aidan_vision.mechanism_audit_analysis.v1",
        "arms": {
            arm: analyze_arm([r for r in rows if r["planner"] == arm], lock, arm, BOOTSTRAP_SEED + 1000 * i) for i, arm in enumerate(arms)
        },
        "H18": budget_moderation(rows, BOOTSTRAP_SEED + 10_000),
        # Descriptive, model-confounded (§4): Gemma@280 minus each replication planner.
        "cross_planner": {
            other: {
                name: cross_planner_did(rows, (PRIMARY_LOW, other), left, right, BOOTSTRAP_SEED + 20_000 + 100 * j + i)
                for i, (name, (left, right)) in enumerate({"gap": GAP, **FAMILY}.items())
            }
            for j, other in enumerate(cross)
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Study 3 Part A registered analysis")
    parser.add_argument("--lock-dir", required=True, type=Path)
    parser.add_argument("--lock-digest", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    lock = load_lock(args.lock_dir, args.lock_digest)
    rows = collect_results(lock, args.output_dir)
    if rows is None:
        print("Study 2 is not analyzed or not every Study 3 attempt is terminal; no analysis written.")
        return 1
    atomic_write_json(args.output_dir / "analysis.json", analyze_mechanism_audit(rows, lock))
    print(f"{len(rows)} rows; analysis written to {args.output_dir / 'analysis.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
