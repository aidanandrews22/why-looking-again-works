"""Post hoc (2026-11-11, second-round review): delivered pixels per native pixel of Florence-2's selected crops,
defined as in paper_audit_supplement.magnification. Run with the argus env from aidan_vision/."""
import json
import statistics
from pathlib import Path
from types import SimpleNamespace

from aidan_vision.roi import get_padded_roi_bbox

O = Path("/home/aidansa/Research/vlm-reasoning/output")
R = O / "study2b_run_20261111/b/main/luna@florence2"
items = {r["sample_id"]: r for r in json.loads((O / "paper_audit_lock_20261108/manifest.json").read_text())}
values: dict[str, list[float]] = {"zoombench": [], "treebench": []}
for sample_id, item in items.items():
    key = sample_id.replace(":", "_")
    localization = json.loads((R / "localization" / f"{key}.json").read_text())
    replay = R / "replay" / key / "replay.json"
    if localization["state"] != "success" or not replay.exists():
        continue
    width, height = json.loads(replay.read_text())["images"]["selected_crop"][0]["size"]
    x1, y1, x2, y2 = get_padded_roi_bbox(SimpleNamespace(size=tuple(item["image_size"])), tuple(int(v) for v in localization["bbox"]))
    values[item["benchmark"]].append(min(width, height) / max(x2 - x1, y2 - y1))
result = {b: dict(zip(("q25", "median", "q75"), statistics.quantiles(v, n=4)), n=len(v)) for b, v in values.items()}
(O / "study2b_run_20261111/posthoc_florence_magnification.json").write_text(json.dumps(result, indent=2))
print(result)
