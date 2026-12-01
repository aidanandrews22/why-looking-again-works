"""Study 3 Part A: why the crop pixels matter (black-box decomposition on ZoomBench).

Implements TEMP-context-visual-reasoning-prereg/pre-registration-mechanism.md §3. Every condition
replays Study 2's frozen history (question, base image, the redacted tool call) with evidence built
from the ground-truth box. An arm is one planner at one visual budget; it takes its history (the
localization outcome, for intention-to-treat, and the evidence dimensions) from a Study 2 planner,
so its images match that planner's Study 2 `full_image` and `oracle_crop` anchors pixel for pixel.

Stages: `lock` (CPU: geometry and every evidence image, hashed) -> `run --smoke --arm NAME` per arm
-> `gate` -> `run --arm NAME` (resumable; one process per arm).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Sequence

from PIL import Image, ImageDraw, ImageFilter

from ..request_audit import RequestAuditWriter
from ..roi import BBox, crop_roi, get_padded_roi_bbox
from .frozen_replay import MAX_SHIFT_IOU, SHIFT_GRID_STEPS, TOOL_TEXT, iou, letterbox
from .paper_audit import (
    MAIN,
    MIN_VRAM_HEADROOM_MIB,
    SMOKE,
    Chat,
    PlannerRunner,
    PlannerSpec,
    _image_inventory,
    _key,
    _provenance,
    _read,
    fit,
    gpu_memory,
    gt_box,
    implementation_hashes as study2_implementation_hashes,
    load_lock as load_study2_lock,
    openai_chat,
    planner_totals,
)
from .paper_audit_analysis import DIRECT, FULL, ORACLE, ZOOMBENCH
from .probe_run import atomic_write_json, sha256_file

CROP_LOWRES = "crop_lowres"
MASKED = "masked_full"
MASKED_BLUR = "masked_full_blur"
BOXED = "boxed_full"
DISTRACTORS = "distractor_set"
DISTRACTORS_BOXED = "distractor_set_boxed"
NEW_CONDITIONS = (CROP_LOWRES, MASKED, MASKED_BLUR, BOXED, DISTRACTORS, DISTRACTORS_BOXED)
ANCHOR_CONDITIONS = (FULL, ORACLE, DIRECT)
FRAMED = "oracle_framed"  # the target slot of distractor_set_boxed

DISTRACTOR_SEED = 20261108
ORDER_SEED = 20261109
N_DISTRACTORS = 3
GRAY = (128, 128, 128)
RED = (255, 0, 0)
BLUR_SIGMA_FRACTION = 0.02  # of the image's longer side
STROKE_FRACTION = 0.005  # of the longer side; at least MIN_STROKE_PX
MIN_STROKE_PX = 3
CAP_SLACK = 0.01
MAX_CONSECUTIVE_ERRORS = 3
LOCK_WORKERS = 12


# ── Geometry and evidence ────────────────────────────────────────────────────


def distractor_boxes(size: tuple[int, int], target: BBox, rng: random.Random) -> list[BBox]:
    """Study 2's shift rule applied in turn: each box minimizes its largest IoU with the target and the
    boxes already chosen, over the same placement grid; it stops when that IoU would exceed 0.10."""
    width, height = size
    w, h = target[2] - target[0], target[3] - target[1]
    xs = sorted({round(i * (width - w) / SHIFT_GRID_STEPS) for i in range(SHIFT_GRID_STEPS + 1)})
    ys = sorted({round(i * (height - h) / SHIFT_GRID_STEPS) for i in range(SHIFT_GRID_STEPS + 1)})
    placements = [(x, y, x + w, y + h) for x in xs for y in ys]
    chosen: list[BBox] = []
    for _ in range(N_DISTRACTORS):
        scored = [(max(iou(box, other) for other in (target, *chosen)), box) for box in placements]
        best = min(score for score, _ in scored)
        if best > MAX_SHIFT_IOU:
            break
        chosen.append(rng.choice([box for score, box in scored if score == best]))
    return chosen


def item_geometry(row: dict) -> dict:
    """The padded target box, crop_lowres's factor, the distractor boxes and the target's slot.

    Every image of an item shares its dimensions, so the encoder's rescale cancels in prereg §3's
    f = r_full / r_crop: f is the target's scale in the letterboxed full image (side / longer side of
    the image) over its scale in the oracle crop (side / padded side), capped at 1.
    """
    width, height = row["image_size"]
    target = gt_box(row)
    padded = get_padded_roi_bbox(SimpleNamespace(size=(width, height)), target)
    side = max(padded[2] - padded[0], padded[3] - padded[1])
    rng = random.Random(f"{DISTRACTOR_SEED}:{row['sample_id']}")
    distractors = distractor_boxes((width, height), target, rng)
    return {
        "gt_box": list(target),
        "padded_box": list(padded),
        "lowres_factor": min(1.0, side / max(width, height)),
        "distractor_boxes": [list(box) for box in distractors],
        "target_slot": rng.randrange(len(distractors) + 1),
    }


def _stroke(longer_side: int) -> int:
    return max(MIN_STROKE_PX, round(STROKE_FRACTION * longer_side))


def evidence_images(row: dict, geometry: dict, size: tuple[int, int]) -> dict[str, Image.Image]:
    """Every distinct evidence image of an item at `size`; conditions list them via `condition_images`."""
    base = Image.open(row["image_path"]).convert("RGB")
    longer = max(base.size)
    x1, y1, x2, y2 = padded = tuple(geometry["padded_box"])
    oracle = fit(crop_roi(base, tuple(geometry["gt_box"])), size)
    factor = geometry["lowres_factor"]
    lowres = oracle
    if factor < 1:
        small = (max(1, round(size[0] * factor)), max(1, round(size[1] * factor)))
        lowres = oracle.resize(small, Image.Resampling.LANCZOS).resize(size, Image.Resampling.LANCZOS)
    target = base.crop(padded)
    masked = Image.new("RGB", base.size, GRAY)
    masked.paste(target, padded[:2])
    blurred = base.filter(ImageFilter.GaussianBlur(BLUR_SIGMA_FRACTION * longer))
    blurred.paste(target, padded[:2])
    boxed = base.copy()
    stroke = _stroke(longer)
    # Drawn just outside the padded box, so the target's pixels are unchanged.
    ImageDraw.Draw(boxed).rectangle((x1 - stroke, y1 - stroke, x2 - 1 + stroke, y2 - 1 + stroke), outline=RED, width=stroke)
    framed = oracle.copy()
    ImageDraw.Draw(framed).rectangle((0, 0, size[0] - 1, size[1] - 1), outline=RED, width=_stroke(max(size)))
    images = {
        FULL: letterbox(base, size),
        ORACLE: oracle,
        CROP_LOWRES: lowres,
        MASKED: letterbox(masked, size),
        MASKED_BLUR: letterbox(blurred, size),
        BOXED: letterbox(boxed, size),
        FRAMED: framed,
    }
    for number, box in enumerate(geometry["distractor_boxes"]):
        images[f"distractor_{number}"] = fit(crop_roi(base, tuple(box)), size)
    return images


def condition_images(condition: str, geometry: dict) -> list[str]:
    """Image names a condition returns, in order; the distractor sets put the target at its slot."""
    if condition not in (DISTRACTORS, DISTRACTORS_BOXED):
        return [condition]
    names = [f"distractor_{n}" for n in range(len(geometry["distractor_boxes"]))]
    names.insert(geometry["target_slot"], ORACLE if condition == DISTRACTORS else FRAMED)
    return names


def size_key(size: Sequence[int]) -> str:
    return f"{size[0]}x{size[1]}"


def _build_item(job: tuple[dict, dict, list[list[int]], str]) -> tuple[str, dict[str, dict[str, str]]]:
    row, geometry, sizes, evidence_root = job
    shas: dict[str, dict[str, str]] = {}
    for size in sizes:
        directory = Path(evidence_root) / _key(row["sample_id"]) / size_key(size)
        directory.mkdir(parents=True, exist_ok=True)
        shas[size_key(size)] = {}
        for name, image in evidence_images(row, geometry, (size[0], size[1])).items():
            path = directory / f"{name}.png"
            image.save(path, format="PNG")
            shas[size_key(size)][name] = sha256_file(path)
    return row["sample_id"], shas


# ── Lock ─────────────────────────────────────────────────────────────────────


def load_arms(config: dict) -> dict[str, dict]:
    """Arms by planner name; each names its Study 2 history planner and whether it re-runs the anchors."""
    arms = {}
    for entry in config["arms"]:
        planner = PlannerSpec(**entry["planner"])
        if planner.name in arms:
            raise ValueError(f"duplicate arm {planner.name}")
        if planner.usd_cap is None and planner.gpu_hours_cap is None:
            raise ValueError(f"{planner.name}: every arm needs a dollar or GPU-hour cap")
        arms[planner.name] = {
            "planner": entry["planner"],
            "history_from": entry["history_from"],
            "conditions": list(NEW_CONDITIONS + (ANCHOR_CONDITIONS if entry["anchors"] else ())),
            "vision_max_soft_tokens": entry.get("vision_max_soft_tokens"),
        }
    return arms


def study2_histories(study2_run_root: Path, planners: set[str], rows: list[dict]) -> dict[str, dict[str, dict]]:
    """Per Study 2 planner and item: its localization state, evidence dimensions and anchor hashes."""
    histories: dict[str, dict[str, dict]] = {}
    for planner in sorted(planners):
        root = Path(study2_run_root) / MAIN / planner
        histories[planner] = {}
        for row in rows:
            key = _key(row["sample_id"])
            state = _read(root / "localization" / f"{key}.json")["state"]
            history: dict = {"state": state, "evidence_size": None}
            if state == "success":
                images = _read(root / "replay" / key / "replay.json")["images"]
                history.update(
                    evidence_size=images[FULL][0]["size"],
                    anchor_sha256={c: images[c][0]["sha256"] for c in (FULL, ORACLE)},
                )
            histories[planner][row["sample_id"]] = history
    return histories


def condition_orders(sample_ids: Sequence[str], arm: str, conditions: Sequence[str]) -> dict[str, list[str]]:
    orders = {}
    for sample_id in sample_ids:
        order = list(conditions)
        random.Random(f"{ORDER_SEED}:{arm}:{sample_id}").shuffle(order)
        orders[sample_id] = order
    return orders


def write_lock(
    lock_dir: Path,
    study2_lock_dir: Path,
    study2_lock_digest: str,
    study2_run_root: Path,
    arms_config: dict,
    prereg: Path,
    workers: int = LOCK_WORKERS,
) -> str:
    """Freeze manifest, plan and every evidence image; return the lock digest. No model access."""
    lock_dir = Path(lock_dir).resolve()
    if (lock_dir / "lock.json").exists():
        raise FileExistsError(f"lock already exists: {lock_dir}")
    study2 = load_study2_lock(study2_lock_dir, study2_lock_digest)
    manifest = [row for row in study2.manifest if row["benchmark"] == ZOOMBENCH]
    sample_ids = [row["sample_id"] for row in manifest]
    smoke = sorted(s for s in study2.plan["smoke_ids"] if s in set(sample_ids))
    arms = load_arms(arms_config)
    histories = study2_histories(study2_run_root, {a["history_from"] for a in arms.values()}, manifest)
    for planner, history in histories.items():
        failed = [s for s in smoke if history[s]["state"] != "success"]
        if failed:
            raise ValueError(f"{planner}: smoke items without a Study 2 history: {failed}")
    geometry = {row["sample_id"]: item_geometry(row) for row in manifest}
    sizes = {
        sid: sorted({tuple(h[sid]["evidence_size"]) for h in histories.values() if h[sid]["evidence_size"]})
        for sid in sample_ids
    }
    evidence_root = lock_dir / "evidence"
    jobs = [(row, geometry[row["sample_id"]], [list(s) for s in sizes[row["sample_id"]]], str(evidence_root)) for row in manifest]
    with ProcessPoolExecutor(workers) as pool:
        evidence = {_key(sid): shas for sid, shas in pool.map(_build_item, jobs, chunksize=4)}
    mismatches = [
        f"{planner}/{sid}/{condition}"
        for planner, history in histories.items()
        for sid, h in history.items()
        if h["state"] == "success"
        for condition in (FULL, ORACLE)
        if evidence[_key(sid)][size_key(h["evidence_size"])][condition] != h["anchor_sha256"][condition]
    ]
    if mismatches:
        raise ValueError(f"rebuilt anchors differ from Study 2's: {mismatches[:10]} ({len(mismatches)} total)")

    def slack(n: int) -> int:
        return math.ceil(n * (1 + CAP_SLACK))

    plan = {
        "schema": "aidan_vision.mechanism_audit_plan.v1",
        "prereg_sha256": sha256_file(prereg),
        "study2": {"lock_dir": str(study2.lock_dir), "lock_digest": study2.digest, "run_root": str(Path(study2_run_root).resolve())},
        "arms": arms,
        "histories": histories,
        "geometry": geometry,
        "smoke_ids": smoke,
        "condition_order": {name: condition_orders(sample_ids, name, arm["conditions"]) for name, arm in arms.items()},
        "caps": {
            name: {
                "planner_calls": slack((len(manifest) + len(smoke)) * len(arm["conditions"])),
                "grounder_calls": 0,
                "usd": arm["planner"].get("usd_cap"),
                "gpu_hours": arm["planner"].get("gpu_hours_cap"),
            }
            for name, arm in arms.items()
        },
        "seeds": {"distractor": DISTRACTOR_SEED, "order": ORDER_SEED},
        "rendering": {
            "gray": GRAY,
            "red": RED,
            "blur_sigma_fraction": BLUR_SIGMA_FRACTION,
            "stroke_fraction": STROKE_FRACTION,
            "min_stroke_px": MIN_STROKE_PX,
            "n_distractors": N_DISTRACTORS,
            "max_distractor_iou": MAX_SHIFT_IOU,
        },
        "tool_text": TOOL_TEXT,
    }
    atomic_write_json(lock_dir / "manifest.json", manifest)
    atomic_write_json(lock_dir / "plan.json", plan)
    atomic_write_json(lock_dir / "evidence.json", evidence)
    atomic_write_json(
        lock_dir / "lock.json",
        {
            "manifest_sha256": sha256_file(lock_dir / "manifest.json"),
            "plan_sha256": sha256_file(lock_dir / "plan.json"),
            "evidence_sha256": sha256_file(lock_dir / "evidence.json"),
            "image_inventory_sha256": _image_inventory(manifest),
            "study2_lock_digest": study2.digest,
            "model_calls_started": False,
        },
    )
    return sha256_file(lock_dir / "lock.json")


@dataclass(frozen=True)
class Lock:
    lock_dir: Path
    digest: str
    manifest: list[dict]
    plan: dict
    evidence: dict


def load_lock(lock_dir: Path, expected_digest: str) -> Lock:
    lock_dir = Path(lock_dir).resolve()
    digest = sha256_file(lock_dir / "lock.json")
    if digest != expected_digest:
        raise ValueError(f"lock digest {digest} != expected {expected_digest}")
    lock = json.loads((lock_dir / "lock.json").read_text())
    manifest = json.loads((lock_dir / "manifest.json").read_text())
    observed = {
        "manifest_sha256": sha256_file(lock_dir / "manifest.json"),
        "plan_sha256": sha256_file(lock_dir / "plan.json"),
        "evidence_sha256": sha256_file(lock_dir / "evidence.json"),
        "image_inventory_sha256": _image_inventory(manifest),
    }
    for key, value in observed.items():
        if lock[key] != value:
            raise ValueError(f"{key} {value} != locked {lock[key]}")
    return Lock(
        lock_dir,
        digest,
        manifest,
        json.loads((lock_dir / "plan.json").read_text()),
        json.loads((lock_dir / "evidence.json").read_text()),
    )


# ── Execution ────────────────────────────────────────────────────────────────


class ArmRunner(PlannerRunner):
    """Answers one arm's conditions with Study 2's audited call path; no localization or grounder."""

    def __init__(
        self,
        lock: Lock,
        run_root: Path,
        phase: str,
        arm: str,
        chat: Chat,
        clock: Callable[[], float] = time.perf_counter,
        vram_reader: Callable[[], list[dict]] | None = None,
    ) -> None:
        spec = lock.plan["arms"][arm]
        self.lock = lock
        self.run_root = Path(run_root).resolve()
        self.phase = phase
        self.planner = PlannerSpec(**spec["planner"])
        self.grounder = None
        self.name = arm
        self.root = self.run_root / phase / arm
        self.server_audit_root = self.run_root / "request_audit"
        self.client_audit = RequestAuditWriter(self.run_root / "client_audit")
        self.chat = chat
        self.clock = clock
        self.vram_reader = vram_reader
        self.caps = lock.plan["caps"][arm]
        self.totals = planner_totals(self.run_root, arm)
        self._ids = itertools.count(time.time_ns())
        self.history = lock.plan["histories"][spec["history_from"]]

    def tag(self, row: dict, step: str) -> str:
        return f"mech:{self.phase}:{self.name}:{row['sample_id']}::{step}"

    def evidence(self, row: dict, condition: str) -> tuple[str, str, list[Path], list[str]] | None:
        """None when the history planner's Study 2 localization failed (intention-to-treat, as its anchors)."""
        history = self.history[row["sample_id"]]
        if history["state"] != "success":
            return None
        key, size = _key(row["sample_id"]), size_key(history["evidence_size"])
        names = condition_images(condition, self.lock.plan["geometry"][row["sample_id"]])
        shas = self.lock.evidence[key][size]
        directory = self.lock.lock_dir / "evidence" / key / size
        return "{}", TOOL_TEXT, [directory / f"{n}.png" for n in names], [shas[n] for n in names]

    def execute(self, rows: list[dict]) -> None:
        consecutive = 0
        for row in rows:
            for condition in self.lock.plan["condition_order"][self.name][row["sample_id"]]:
                failed = self.answer(row, condition).get("failure") == "answer_error"
                consecutive = consecutive + 1 if failed else 0
                if consecutive >= MAX_CONSECUTIVE_ERRORS:
                    raise RuntimeError(f"stopped after {consecutive} consecutive answer errors")
        if self.phase == SMOKE and self.vram_reader is not None:
            atomic_write_json(self.root / "vram.json", {"gpus": self.vram_reader()})


# ── Gates and CLI ────────────────────────────────────────────────────────────


def implementation_hashes() -> dict[str, str]:
    return study2_implementation_hashes() | {"benchmarks/mechanism_audit.py": sha256_file(Path(__file__))}


def check_smoke_gate(lock: Lock, run_root: Path) -> dict:
    """Operational checks on the smoke rows; prediction correctness is not a criterion."""
    run_root = Path(run_root)
    rows = [r for r in lock.manifest if r["sample_id"] in lock.plan["smoke_ids"]]
    errors: list[str] = []
    vram: dict[str, list[dict]] = {}
    for name, arm in lock.plan["arms"].items():
        planner = PlannerSpec(**arm["planner"])
        root = run_root / SMOKE / name
        if planner.server_audit:
            if not (root / "vram.json").exists():
                errors.append(f"{name}: no smoke run")
                continue
            vram[name] = _read(root / "vram.json")["gpus"]
            planner_gpu = next(g for g in vram[name] if g["index"] == 0)
            if planner_gpu["total_mib"] - planner_gpu["used_mib"] < MIN_VRAM_HEADROOM_MIB:
                errors.append(f"{name}: GPU 0 VRAM headroom below {MIN_VRAM_HEADROOM_MIB} MiB")
        if arm["vision_max_soft_tokens"] is not None:
            preflight = run_root / "server_preflight" / f"{name}.json"
            served = _read(preflight).get("max_soft_tokens") if preflight.exists() else None
            if served != arm["vision_max_soft_tokens"]:
                errors.append(f"{name}: server preflight max_soft_tokens {served} != {arm['vision_max_soft_tokens']}")
        history = lock.plan["histories"][arm["history_from"]]
        for row in rows:
            sid, key = row["sample_id"], _key(row["sample_id"])
            size = tuple(history[sid]["evidence_size"])
            directory = lock.lock_dir / "evidence" / key / size_key(size)
            for image_name, sha in lock.evidence[key][size_key(size)].items():
                path = directory / f"{image_name}.png"
                if sha256_file(path) != sha or Image.open(path).size != size:
                    errors.append(f"{name}/{sid}: evidence {image_name} differs from the lock")
            for condition in arm["conditions"]:
                path = root / "results" / key / f"{condition}.json"
                if not path.exists():
                    errors.append(f"{name}/{sid}/{condition}: missing")
                    continue
                result = _read(path)
                if result.get("failure"):
                    errors.append(f"{name}/{sid}/{condition}: {result['failure']}: {result.get('error_message', '')}")
                for outcome in result["outcomes"]:
                    if outcome["content_has_thought_marker"]:
                        errors.append(f"{name}/{sid}/{condition}: thought-channel leakage in content")
                    server = outcome.get("server")
                    if planner.server_audit and (server is None or server.get("max_seq_len") != planner.server_max_seq_len):
                        errors.append(f"{name}/{sid}/{condition}: server max_seq_len is not {planner.server_max_seq_len}")
        calls = planner_totals(run_root, name)["planner_calls"]
        if calls != len(rows) * len(arm["conditions"]):
            errors.append(f"{name}: smoke planner calls {calls}, expected {len(rows) * len(arm['conditions'])}")
    return {
        "schema": "aidan_vision.mechanism_audit_smoke_gate.v1",
        "sample_ids": [row["sample_id"] for row in rows],
        "passed": not errors,
        "errors": errors,
        "vram": vram,
        "prediction_correctness_required": False,
        "implementation_hashes": implementation_hashes(),
    }


def _run_command(args: argparse.Namespace, chats: dict[str, Chat] | None, vram_reader: Callable[[], list[dict]]) -> int:
    lock = load_lock(args.lock_dir, args.lock_digest)
    run_root = Path(args.output_dir).resolve()
    hashes = implementation_hashes()
    stage = f"{SMOKE if args.smoke else MAIN}_{args.arm}"
    started = datetime.now(UTC)
    atomic_write_json(
        run_root / "run_headers" / f"{stage}_{started.strftime('%Y%m%dT%H%M%SZ')}.json",
        {
            "schema": "aidan_vision.mechanism_audit_header.v1",
            "created_at": started.isoformat(),
            "lock_dir": str(lock.lock_dir),
            "lock_digest": lock.digest,
            "stage": stage,
            "dry_run": args.dry_run,
            "implementation_hashes": hashes,
            "provenance": _provenance(sys.argv[1:]),
        },
    )
    if args.dry_run:
        print(f"Dry run validated lock {lock.digest} ({len(lock.manifest)} items); no model calls started.")
        return 0
    if not args.smoke:
        gate_path = run_root / "smoke_gate.json"
        gate = _read(gate_path) if gate_path.exists() else {}
        if gate.get("passed") is not True or gate.get("implementation_hashes") != hashes:
            raise SystemExit(f"full execution requires a passing smoke gate for this implementation at {gate_path}")
    phase = SMOKE if args.smoke else MAIN
    rows = [r for r in lock.manifest if not args.smoke or r["sample_id"] in lock.plan["smoke_ids"]]
    planner = PlannerSpec(**lock.plan["arms"][args.arm]["planner"])
    chat = (chats or {}).get(args.arm) or openai_chat(planner)
    ArmRunner(lock, run_root, phase, args.arm, chat, vram_reader=vram_reader).execute(rows)
    return 0


def main(
    argv: Sequence[str] | None = None,
    *,
    chats: dict[str, Chat] | None = None,
    vram_reader: Callable[[], list[dict]] = gpu_memory,
) -> int:
    parser = argparse.ArgumentParser(description="Study 3 Part A: mechanism decomposition on ZoomBench")
    commands = parser.add_subparsers(dest="command", required=True)
    lock_parser = commands.add_parser("lock", help="build geometry and evidence images; no model access")
    lock_parser.add_argument("--study2-lock-dir", required=True, type=Path)
    lock_parser.add_argument("--study2-lock-digest", required=True)
    lock_parser.add_argument("--study2-run-root", required=True, type=Path)
    lock_parser.add_argument("--arms", required=True, type=Path)
    lock_parser.add_argument("--prereg", required=True, type=Path)
    lock_parser.add_argument("--output-dir", required=True, type=Path)
    for name in ("run", "gate"):
        sub = commands.add_parser(name)
        sub.add_argument("--lock-dir", required=True, type=Path)
        sub.add_argument("--lock-digest", required=True)
        sub.add_argument("--output-dir", required=True, type=Path)
        if name == "run":
            sub.add_argument("--arm", required=True)
            sub.add_argument("--smoke", action="store_true", help="the smoke rows, under smoke/")
            sub.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "lock":
        digest = write_lock(
            args.output_dir,
            args.study2_lock_dir,
            args.study2_lock_digest,
            args.study2_run_root,
            json.loads(args.arms.read_text()),
            args.prereg,
        )
        print(f"Mechanism-audit lock -> {args.output_dir}\nlock digest: {digest}")
        return 0
    if args.command == "gate":
        lock = load_lock(args.lock_dir, args.lock_digest)
        gate = check_smoke_gate(lock, args.output_dir)
        atomic_write_json(Path(args.output_dir) / "smoke_gate.json", gate)
        print(json.dumps({"smoke_passed": gate["passed"], "errors": gate["errors"]}, indent=2))
        return 0 if gate["passed"] else 1
    return _run_command(args, chats, vram_reader)


if __name__ == "__main__":
    raise SystemExit(main())
