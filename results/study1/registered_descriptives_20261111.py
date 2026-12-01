"""Study 1's registered descriptives (prereg §6: latency, answer turns, detector calls, selected/shifted box area,
selected-shifted IoU), computed 2026-11-11 at the second-round review from the run's raw records."""
import json
import statistics
from pathlib import Path

R = Path(__file__).resolve().parent
VSTAR = Path("/home/aidansa/.cache/huggingface/hub/datasets--craigwu--vstar_bench/snapshots/d9ae62c903da0c98336e85c5ee89cd863b04b4da")
MANIFEST = {r["sample_id"]: r for r in json.loads((R.parent / "frozen_replay_dry_20261025/manifest.json").read_text())}


def gt_iou(sample_id, box):
    x, y, w, h = json.loads((VSTAR / Path(MANIFEST[sample_id]["source_image"]).with_suffix(".json")).read_text())["bbox"][0]
    return iou(box, (x, y, x + w, y + h))
CONDITIONS = ("selected_crop_replay", "full_image_replay", "shifted_crop_replay", "black_crop_replay", "direct_one_turn")


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def quartiles(values):
    q = statistics.quantiles(values, n=4)
    return {"q25": q[0], "median": q[1], "q75": q[2], "n": len(values)}


out = {}
for stratum in ("primary", "secondary"):
    locs = [json.loads(p.read_text()) for p in sorted((R / "localization").glob("*.json"))]
    locs = [l for l in locs if l["stratum"] == stratum]
    ok = [l for l in locs if l["state"] == "success"]
    area, shifted_area, overlap, fallback = [], [], [], 0
    for l in ok:
        replay = json.loads((R / "replay" / l["sample_id"].replace(":", "_") / "replay.json").read_text())
        w, h = l["image_size"]
        box = l["bbox"]
        area.append((box[2] - box[0]) * (box[3] - box[1]) / (w * h))
        if replay["shift_fallback_from"]:
            fallback += 1
            continue
        s = replay["shift_bbox"]
        shifted_area.append((s[2] - s[0]) * (s[3] - s[1]) / (w * h))
        overlap.append(iou(box, s))
    results = {c: [json.loads(p.read_text()) for p in sorted((R / "results").glob(f"*/{c}.json"))] for c in CONDITIONS}
    out[stratum] = {
        "localization": {
            "n": len(locs),
            "failures": len(locs) - len(ok),
            "latency_seconds": quartiles([l["elapsed_seconds"] for l in ok]),
            "detector_calls": sum(l["detector_calls"] for l in ok),
            "answer_calls": sum(l["answer_calls"] for l in ok),
        },
        "selected_box_area_fraction": quartiles(area),
        "shifted_box_area_fraction": quartiles(shifted_area),
        "selected_shifted_iou": {**quartiles(overlap), "max": max(overlap)},
        "selected_gt_iou": {**quartiles(gt := [gt_iou(l["sample_id"], l["bbox"]) for l in ok]), "ge_0.5": sum(v >= 0.5 for v in gt) / len(gt), "lt_0.1": sum(v < 0.1 for v in gt) / len(gt)},
        "shift_fallbacks": fallback,
        "answer_latency_seconds": {c: quartiles([r["elapsed_seconds"] for r in rs if r["stratum"] == stratum and "elapsed_seconds" in r]) for c, rs in results.items()},
        "answer_turns": {c: sum(r["answer_calls"] for r in rs if r["stratum"] == stratum) for c, rs in results.items()},
    }
(R / "registered_descriptives_20261111.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=1)[:3000])
