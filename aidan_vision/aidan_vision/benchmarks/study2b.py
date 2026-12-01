"""Study 2b: two controls added after Study 2's results (pre-registration-study2b.md).

(a) Luna's own pre-call reasoning, replayed into the scaffold and oracle-crop conditions (ZoomBench, API only).
(b) A non-Qwen grounder (Florence-2-large phrase grounding) re-grounding Luna's saved Study 2 queries.

Both reuse Study 2's locked items, prompts, request builders and `PlannerRunner` without modifying them.
Stages: `lock` -> `run --part a|b --smoke` -> `gate` -> `run --part a|b` -> `analyze`.
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import os
import random
import re
import shutil
import sys
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Callable, Sequence

from PIL import Image

from ..request_audit import RUN_TAG_HEADER, RequestAuditWriter
from ..roi import BBox, crop_roi
from ..vlm import ROIResult
from .frozen_replay import TOOL_TEXT, iou
from .frozen_replay_analysis import _matched, _meets_support, holm
from .paper_audit import (
    AGENT_TIMEOUT_SECONDS,
    GROUNDED_CONDITIONS,
    MAIN,
    SKIPPED_TEXT,
    SMOKE,
    CapReached,
    Chat,
    Lock as Study2Lock,
    PlannerRunner,
    _key,
    _provenance,
    _read,
    chat_completion_message,
    collect_results,
    direct_request,
    gt_box,
    load_lock as load_study2_lock,
    localization_request,
    openai_chat,
    planner_totals,
    replay_request,
    request_errors,
    responses_message,
    responses_request,
    run_name,
    score,
)
from .paper_audit_analysis import BLACK, DIRECT, FULL, ORACLE, SCAFFOLD, SELECTED, SHIFTED, ZOOMBENCH, _maybe_contrast
from .probe_run import atomic_write_json, sha256_file

PLANNER = "luna"
SCAFFOLD_REASONING = "scaffold_reasoning"
SCAFFOLD_SUMMARY = "scaffold_summary_text"
ORACLE_REASONING = "oracle_crop_reasoning"
PART_A_CONDITIONS = (DIRECT, SCAFFOLD, SCAFFOLD_REASONING, SCAFFOLD_SUMMARY, ORACLE, ORACLE_REASONING)
WITH_REASONING = (SCAFFOLD_REASONING, ORACLE_REASONING)
# Amendment (pre-registration-study2b.md §(a′)): Qwen3.8's visible pre-call thinking, replayed as assistant text.
QWEN = "qwen38"
SCAFFOLD_TEXT = "scaffold_reasoning_text"
ORACLE_TEXT = "oracle_crop_reasoning_text"
PART_A2_CONDITIONS = (DIRECT, SCAFFOLD, SCAFFOLD_TEXT, ORACLE, ORACLE_TEXT)
WITH_TEXT = (SCAFFOLD_TEXT, ORACLE_TEXT)
ORDER_SEED_A2 = 20261116
GPU_HOURS_CAP_A2 = 20.0
ORDER_SEED = 20261114
BOOTSTRAP_SEED = 20261115
USD_CAP = 20.0
CAP_SLACK = 0.01

GROUNDER = "florence2"
FLORENCE_MODEL = "florence-community/Florence-2-large"
FLORENCE_REVISION = "4271c66b88cdbc05735372ec13b2360108de5317"
FLORENCE_TASK = "<CAPTION_TO_PHRASE_GROUNDING>"
ZOOM_PREFIX = re.compile(r"^\s*zoom(?:\s+in)?(?:\s+(?:on|into|to))?\s+", re.IGNORECASE)


# ── Lock ─────────────────────────────────────────────────────────────────────


def write_lock(lock_dir: Path, study2_lock_dir: Path, study2_digest: str, study2_run_root: Path, prereg: Path) -> str:
    """Freeze Part (a)'s items, orders and oracle crops, and Part (b)'s grounder; return the digest."""
    lock_dir = Path(lock_dir).resolve()
    if (lock_dir / "lock.json").exists():
        raise FileExistsError(f"lock already exists: {lock_dir}")
    study2 = load_study2_lock(study2_lock_dir, study2_digest)
    zoombench = [r for r in study2.manifest if r["benchmark"] == ZOOMBENCH]
    oracle = {}
    for row in zoombench:
        path = lock_dir / "oracle" / f"{_key(row['sample_id'])}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        crop_roi(Image.open(row["image_path"]).convert("RGB"), gt_box(row)).save(path, format="PNG")
        oracle[row["sample_id"]] = sha256_file(path)
    orders = {}
    for row in zoombench:
        order = list(PART_A_CONDITIONS)
        random.Random(f"{ORDER_SEED}:{row['sample_id']}").shuffle(order)
        orders[row["sample_id"]] = order
    calls_a = (len(zoombench) + 1) * (1 + len(PART_A_CONDITIONS))
    plan = {
        "schema": "aidan_vision.study2b_plan.v1",
        "prereg_sha256": sha256_file(prereg),
        "study2": {
            "lock_dir": str(study2.lock_dir),
            "lock_digest": study2.digest,
            "run_root": str(Path(study2_run_root).resolve()),
            "analysis_sha256": sha256_file(Path(study2_run_root) / "analysis.json"),
        },
        "part_a": {
            "sample_ids": [r["sample_id"] for r in zoombench],
            "smoke_ids": ["zoombench:590"],
            "conditions": list(PART_A_CONDITIONS),
            "condition_order": orders,
            "oracle_sha256": oracle,
            "caps": {"planner_calls": int(calls_a * (1 + CAP_SLACK)) + 1, "usd": USD_CAP},
            "reasoning": {"summary": "auto", "include": ["reasoning.encrypted_content"]},
        },
        "part_b": {
            "grounder": {"model": FLORENCE_MODEL, "revision": FLORENCE_REVISION, "task": FLORENCE_TASK, "num_beams": 3, "max_new_tokens": 256},
            "zoom_prefix_regex": ZOOM_PREFIX.pattern,
            "conditions": list(GROUNDED_CONDITIONS),
            "condition_order_from": f"{PLANNER}@qwen3vl",
            "smoke_ids": study2.plan["smoke_ids"],
        },
        "seeds": {"order": ORDER_SEED, "bootstrap": BOOTSTRAP_SEED},
    }
    atomic_write_json(lock_dir / "plan.json", plan)
    atomic_write_json(lock_dir / "lock.json", {"plan_sha256": sha256_file(lock_dir / "plan.json"), "model_calls_started": False})
    return sha256_file(lock_dir / "lock.json")


def write_amendment(amendment_dir: Path, lock: "Lock", prereg: Path) -> str:
    """Freeze Part (a′): Qwen3.8 on Part (a)'s items and oracle crops; return the amendment digest."""
    amendment_dir = Path(amendment_dir).resolve()
    if (amendment_dir / "lock.json").exists():
        raise FileExistsError(f"amendment already exists: {amendment_dir}")
    sample_ids = lock.plan["part_a"]["sample_ids"]
    orders = {}
    for sample_id in sample_ids:
        order = list(PART_A2_CONDITIONS)
        random.Random(f"{ORDER_SEED_A2}:{sample_id}").shuffle(order)
        orders[sample_id] = order
    calls = (len(sample_ids) + 1) * (1 + len(PART_A2_CONDITIONS))
    plan = {
        "schema": "aidan_vision.study2b_amendment_a2.v1",
        "prereg_sha256": sha256_file(prereg),
        "base_lock_digest": lock.digest,
        "planner": QWEN,
        "sample_ids": sample_ids,
        "smoke_ids": lock.plan["part_a"]["smoke_ids"],
        "conditions": list(PART_A2_CONDITIONS),
        "condition_order": orders,
        "caps": {"planner_calls": int(calls * (1 + CAP_SLACK)) + 1, "gpu_hours": GPU_HOURS_CAP_A2},
        "seeds": {"order": ORDER_SEED_A2},
    }
    atomic_write_json(amendment_dir / "plan.json", plan)
    atomic_write_json(amendment_dir / "lock.json", {"plan_sha256": sha256_file(amendment_dir / "plan.json"), "model_calls_started": False})
    return sha256_file(amendment_dir / "lock.json")


@dataclasses.dataclass(frozen=True)
class Lock:
    lock_dir: Path
    digest: str
    plan: dict
    study2: Study2Lock


def _verified_plan(lock_dir: Path, expected_digest: str) -> dict:
    digest = sha256_file(lock_dir / "lock.json")
    if digest != expected_digest:
        raise ValueError(f"lock digest {digest} != expected {expected_digest}")
    if json.loads((lock_dir / "lock.json").read_text())["plan_sha256"] != sha256_file(lock_dir / "plan.json"):
        raise ValueError(f"plan.json differs from the lock in {lock_dir}")
    return json.loads((lock_dir / "plan.json").read_text())


def load_lock(lock_dir: Path, expected_digest: str, amendment: tuple[Path, str] | None = None) -> Lock:
    """The Study 2b lock; with an amendment, its Part (a′) plan is added as `part_a2`."""
    lock_dir = Path(lock_dir).resolve()
    plan = _verified_plan(lock_dir, expected_digest)
    if amendment is not None:
        part_a2 = _verified_plan(Path(amendment[0]).resolve(), amendment[1])
        if part_a2["base_lock_digest"] != expected_digest:
            raise ValueError("the amendment belongs to another Study 2b lock")
        plan = {**plan, "part_a2": part_a2}
    study2 = load_study2_lock(Path(plan["study2"]["lock_dir"]), plan["study2"]["lock_digest"])
    for sample_id, sha in plan["part_a"]["oracle_sha256"].items():
        if sha256_file(lock_dir / "oracle" / f"{_key(sample_id)}.png") != sha:
            raise ValueError(f"oracle image for {sample_id} differs from the lock")
    return Lock(lock_dir, expected_digest, plan, study2)


# ── Part (a): Luna's own reasoning ───────────────────────────────────────────


def reasoning_chat(planner) -> Chat:
    """Luna via the Responses API; captures reasoning items, or replays them before the function call.

    `capture_reasoning` asks for encrypted reasoning and summaries; `prior_reasoning` (items) or
    `prior_text` (a visible assistant message) is inserted immediately before the function call.
    """
    from openai import OpenAI

    client = OpenAI(api_key=os.environ[planner.api_key_env], max_retries=0, timeout=AGENT_TIMEOUT_SECONDS)

    def chat(request: dict, run_tag: str) -> dict:
        body = responses_request({k: v for k, v in request.items() if k not in ("capture_reasoning", "prior_reasoning", "prior_text")}, planner.max_image_patches)
        resized_images = body.pop("resized_images")
        if request.get("capture_reasoning"):
            body["include"] = ["reasoning.encrypted_content"]
            body["reasoning"] = {**body.get("reasoning", {}), "summary": "auto"}
        prior = request.get("prior_reasoning") or (
            [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": request["prior_text"]}]}]
            if request.get("prior_text")
            else []
        )
        if prior:
            at = next(i for i, item in enumerate(body["input"]) if item.get("type") == "function_call")
            body["input"][at:at] = prior
        response = client.responses.create(**body).model_dump()
        message = responses_message(response)
        message["outcome"]["resized_images"] = resized_images
        reasoning = [item for item in response["output"] if item["type"] == "reasoning"]
        message["reasoning_items"] = [
            {"type": "reasoning", "id": r["id"], "summary": r.get("summary") or [], "encrypted_content": r.get("encrypted_content")}
            for r in reasoning
        ]
        message["outcome"]["reasoning_tokens"] = ((response.get("usage") or {}).get("output_tokens_details") or {}).get("reasoning_tokens")
        return message

    return chat


def qwen_chat(planner) -> Chat:
    """Study 2's chat-completions call, keeping the server's `reasoning_content` (the pre-answer thinking)."""
    from openai import OpenAI

    client = OpenAI(base_url=planner.base_url, api_key="local", max_retries=0, timeout=AGENT_TIMEOUT_SECONDS)

    def chat(request: dict, run_tag: str) -> dict:
        body = dict(request)
        extra_body = body.pop("extra_body", None)
        completion = client.chat.completions.create(**body, extra_headers={RUN_TAG_HEADER: run_tag}, extra_body=extra_body).model_dump()
        message = chat_completion_message(completion)
        message["reasoning_text"] = completion["choices"][0]["message"].get("reasoning_content") or ""
        return message

    return chat


class ReasoningRunner(PlannerRunner):
    """Part (a) (Luna, encrypted reasoning) or (a′) (Qwen3.8, visible thinking): one reasoning-capturing
    localization per item, then every registered answer from that history."""

    def __init__(self, lock: Lock, part: str, run_root: Path, phase: str, chat: Chat, clock: Callable[[], float] = time.perf_counter) -> None:
        self.lock = lock
        self.part = part
        self.spec = lock.plan[f"part_{part}"]
        self.run_root = Path(run_root).resolve()
        self.phase = phase
        self.planner = lock.study2.planners[self.spec.get("planner", PLANNER)]
        self.grounder = None
        self.name = self.planner.name
        self.root = self.run_root / phase / self.name
        self.server_audit_root = self.run_root / "request_audit"
        self.client_audit = RequestAuditWriter(self.run_root / "client_audit")
        self.chat = chat
        self.clock = clock
        self.caps = {"usd": None, "gpu_hours": None, **self.spec["caps"], "grounder_calls": 0}
        self.totals = planner_totals(self.run_root, self.name)
        self._ids = itertools.count(time.time_ns())

    def tag(self, row: dict, step: str) -> str:
        return f"s2b:{self.part}:{self.phase}:{self.name}:{row['sample_id']}::{step}"

    def localize(self, row: dict) -> dict:
        path = self.root / "localization" / f"{_key(row['sample_id'])}.json"
        if path.exists():
            return _read(path)
        self._check_caps(1)
        record = {**self._record(row, "localize"), "state": "error"}
        try:
            request = localization_request(self.planner, row)
            if self.planner.api == "responses":
                request["capture_reasoning"] = True
            message = self._call(request, record["run_tag"], record)
            if self.planner.api == "responses":
                record["reasoning_items"] = message["reasoning_items"]
                record["summary_text"] = "\n\n".join(s["text"] for r in message["reasoning_items"] for s in r["summary"])
            else:
                record["reasoning_text"] = message["reasoning_text"]
            calls = message.get("tool_calls") or []
            query = json.loads(calls[0]["function"]["arguments"]).get("prompt") if len(calls) == 1 else None
            if not isinstance(query, str) or not query.strip():
                raise RuntimeError(f"policy issued {len(calls)} tool calls without a usable prompt")
            record.update(state="success", localization_query=query, tool_arguments=calls[0]["function"]["arguments"])
        except CapReached:
            raise
        except Exception as error:
            record.update(error_type=type(error).__name__, error_message=str(error), traceback=traceback.format_exc())
        return self._write(path, record)

    def request(self, row: dict, condition: str, localization: dict) -> tuple[dict, list[str]]:
        if condition == DIRECT:
            return direct_request(self.planner, row), []
        if condition in (ORACLE, ORACLE_REASONING, ORACLE_TEXT):
            image = self.lock.lock_dir / "oracle" / f"{_key(row['sample_id'])}.png"
            request = replay_request(self.planner, row, "{}", TOOL_TEXT, [image])
            shas = [self.lock.plan["part_a"]["oracle_sha256"][row["sample_id"]]]
        else:
            request, shas = replay_request(self.planner, row, localization["tool_arguments"], SKIPPED_TEXT, []), []
        if condition in WITH_REASONING:
            request["prior_reasoning"] = localization["reasoning_items"]
        if condition == SCAFFOLD_SUMMARY:
            request["prior_text"] = localization["summary_text"]
        if condition in WITH_TEXT:
            request["messages"][2]["content"] = localization["reasoning_text"]
        return request, shas

    def answer(self, row: dict, condition: str) -> dict:
        path = self.root / "results" / _key(row["sample_id"]) / f"{condition}.json"
        if path.exists():
            return _read(path)
        record = self._record(row, condition)
        localization = self.localize(row)
        if condition != DIRECT and localization["state"] != "success":
            return self._write(path, {**record, "failure": "replay_unavailable", **score("", row)})
        if (condition == SCAFFOLD_SUMMARY and not localization["summary_text"]) or (condition in WITH_TEXT and not localization["reasoning_text"]):
            return self._write(path, {**record, "failure": "no_reasoning", **score("", row)})
        self._check_caps(1)
        try:
            request, shas = self.request(row, condition, localization)
            errors = request_errors(request, row, shas)
            if errors:
                raise RuntimeError("; ".join(errors))
            message = self._call(request, record["run_tag"], record)
            record["emitted_tool_call"] = bool(message.get("tool_calls"))
            record.update(score("" if record["emitted_tool_call"] else (message.get("content") or ""), row))
        except CapReached:
            raise
        except Exception as error:
            record.update(failure="answer_error", error_type=type(error).__name__, error_message=str(error), traceback=traceback.format_exc(), **score("", row))
        return self._write(path, record)

    def execute(self, rows: list[dict]) -> None:
        for row in rows:
            for condition in self.spec["condition_order"][row["sample_id"]]:
                self.answer(row, condition)


# ── Part (b): Florence-2 as grounder ─────────────────────────────────────────


class FlorenceGrounder:
    """Florence-2-large phrase grounding of the planner's query, without its leading zoom instruction."""

    def __init__(self) -> None:
        import torch
        from transformers import AutoProcessor, Florence2ForConditionalGeneration

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(FLORENCE_MODEL, revision=FLORENCE_REVISION)
        self.model = Florence2ForConditionalGeneration.from_pretrained(
            FLORENCE_MODEL, revision=FLORENCE_REVISION, dtype=torch.bfloat16
        ).to("cuda").eval()

    def detect_roi(self, image: str | Image.Image, prompt: str, extra_images: list | None = None) -> ROIResult:
        img = (Image.open(image) if isinstance(image, str) else image).convert("RGB")
        phrase = ZOOM_PREFIX.sub("", prompt).strip()
        if not phrase:
            raise ValueError("query is empty after removing the zoom instruction")
        inputs = self.processor(text=FLORENCE_TASK + phrase, images=img, return_tensors="pt").to("cuda", self.torch.bfloat16)
        with self.torch.no_grad():
            ids = self.model.generate(**inputs, max_new_tokens=256, num_beams=3, do_sample=False)
        text = self.processor.batch_decode(ids, skip_special_tokens=False)[0]
        parsed = self.processor.post_process_generation(text, task=FLORENCE_TASK, image_size=img.size)[FLORENCE_TASK]
        if not parsed["bboxes"]:
            raise ValueError("Florence-2 returned no box")
        width, height = img.size
        x1, y1, x2, y2 = parsed["bboxes"][0]
        bbox: BBox = (max(0, int(x1)), max(0, int(y1)), min(width, int(round(x2))), min(height, int(round(y2))))
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            raise ValueError(f"degenerate box {bbox}")
        return ROIResult(crop=crop_roi(img, bbox), bbox=bbox, label=parsed["labels"][0].strip())

    def release(self) -> None:
        del self.model
        self.torch.cuda.empty_cache()


def part_b_runner(lock: Lock, run_root: Path, phase: str, chat: Chat, detector_factory: Callable) -> PlannerRunner:
    """Study 2's runner as a further grounder, over a run root holding copies of Luna's Study 2 localizations."""
    study2 = lock.study2
    orders = study2.plan["condition_order"]
    plan = {**study2.plan, "condition_order": {**orders, f"{PLANNER}@{GROUNDER}": orders[lock.plan["part_b"]["condition_order_from"]]}}
    source = Path(lock.plan["study2"]["run_root"]) / phase / PLANNER / "localization"
    target = Path(run_root) / phase / PLANNER / "localization"
    if not target.exists():
        shutil.copytree(source, target)
    return PlannerRunner(
        dataclasses.replace(study2, plan=plan), run_root, phase, study2.planners[PLANNER], GROUNDER, chat, detector_factory, None
    )


# ── Gate, analysis and CLI ───────────────────────────────────────────────────


def implementation_sha() -> str:
    return sha256_file(Path(__file__))


def check_smoke(lock: Lock, run_root: Path, part: str) -> dict:
    errors = []
    spec = lock.plan.get(f"part_{part}", {})
    a = Path(run_root) / part / SMOKE / lock.study2.planners[spec.get("planner", PLANNER)].name if part != "b" else None
    for sample_id in spec["smoke_ids"] if a else []:
        key = _key(sample_id)
        localization = _read(a / "localization" / f"{key}.json") if (a / "localization" / f"{key}.json").exists() else None
        if localization is None or localization["state"] != "success":
            errors.append(f"{part}/{sample_id}: localization {localization and localization.get('error_message')}")
            continue
        if not (localization.get("reasoning_text") or any(r.get("encrypted_content") for r in localization.get("reasoning_items", []))):
            errors.append(f"{part}/{sample_id}: no pre-call reasoning captured")
        for condition in spec["conditions"]:
            path = a / "results" / key / f"{condition}.json"
            result = _read(path) if path.exists() else {"failure": "missing"}
            if result.get("failure"):
                errors.append(f"{part}/{sample_id}/{condition}: {result['failure']}: {result.get('error_message', '')[:200]}")
    b = Path(run_root) / "b" / SMOKE / f"{PLANNER}@{GROUNDER}"
    for sample_id in lock.plan["part_b"]["smoke_ids"] if part == "b" else []:
        key = _key(sample_id)
        localization = _read(b / "localization" / f"{key}.json") if (b / "localization" / f"{key}.json").exists() else None
        if localization is None or localization["state"] != "success":
            errors.append(f"b/{sample_id}: grounding {localization and localization.get('error_message')}")
        for condition in GROUNDED_CONDITIONS:
            path = b / "results" / key / f"{condition}.json"
            result = _read(path) if path.exists() else {"failure": "missing"}
            if result.get("failure"):
                errors.append(f"b/{sample_id}/{condition}: {result['failure']}: {result.get('error_message', '')[:200]}")
    return {"schema": "aidan_vision.study2b_smoke_gate.v1", "part": part, "passed": not errors, "errors": errors, "implementation_sha256": implementation_sha()}


def _verdict(contrast: dict | None, falsify_if_supported: bool) -> str:
    if contrast is None:
        return "inconclusive"
    if _meets_support(contrast):
        return "falsified" if falsify_if_supported else "supported"
    if _matched(contrast):
        return "supported" if falsify_if_supported else "falsified"
    return "inconclusive"


def _family(rows: list[dict], pairs: Sequence[tuple[str, str]], seed: int) -> list[dict | None]:
    contrasts = [_maybe_contrast(rows, left, right, seed + i) for i, (left, right) in enumerate(pairs)]
    present = [c for c in contrasts if c]
    for contrast, adjusted in zip(present, holm([c["p_exact"] for c in present])):
        contrast["p_holm"] = adjusted
    return contrasts


def analyze_reasoning(lock: Lock, run_root: Path, part: str) -> dict | None:
    """H22 and H23 for Part (a) (Luna, encrypted reasoning) or (a′) (Qwen3.8, visible thinking)."""
    spec = lock.plan.get(f"part_{part}")
    if spec is None:
        return None
    planner = spec.get("planner", PLANNER)
    scaffold, oracle = (SCAFFOLD_REASONING, ORACLE_REASONING) if part == "a" else (SCAFFOLD_TEXT, ORACLE_TEXT)
    root = Path(run_root) / part / MAIN / planner
    rows = []
    for sample_id in spec["sample_ids"]:
        paths = [root / "results" / _key(sample_id) / f"{c}.json" for c in spec["conditions"]]
        if not all(p.exists() for p in paths):
            return None
        rows += [_read(p) for p in paths]
    localizations = [_read(p) for p in sorted((root / "localization").glob("*.json"))]
    h22, h23 = _family(rows, ((scaffold, DIRECT), (oracle, scaffold)), BOOTSTRAP_SEED)
    pairs = ((scaffold, SCAFFOLD), (oracle, ORACLE), (SCAFFOLD, DIRECT), (ORACLE, DIRECT)) + (((SCAFFOLD_SUMMARY, DIRECT),) if part == "a" else ())
    n = len(spec["sample_ids"])
    out = {
        "planner": planner,
        "accuracy": {c: sum(r["correct"] for r in rows if r["condition"] == c) / n for c in spec["conditions"]},
        "parse_rate": {c: sum(r["parse_ok"] for r in rows if r["condition"] == c) / n for c in spec["conditions"]},
        "tool_call_instead_of_answer": {c: sum(bool(r.get("emitted_tool_call")) for r in rows if r["condition"] == c) for c in spec["conditions"]},
        "failures": {c: sum(bool(r.get("failure")) for r in rows if r["condition"] == c) for c in spec["conditions"]},
        "H22": h22,
        "H23": h23,
        "decisions": {"H22": _verdict(h22, falsify_if_supported=True), "H23": _verdict(h23, falsify_if_supported=False)},
        "descriptive": {f"{l}-{r}": _maybe_contrast(rows, l, r, BOOTSTRAP_SEED + 10 + i) for i, (l, r) in enumerate(pairs)},
        "localization_failures": sum(l["state"] != "success" for l in localizations),
        "usd": sum(r["usd"] for r in rows) + sum(l["usd"] for l in localizations),
        "planner_hours": (sum(r["planner_seconds"] for r in rows) + sum(l["planner_seconds"] for l in localizations)) / 3600,
    }
    if part == "a2":
        texts = sorted(len(l.get("reasoning_text") or "") for l in localizations)
        study2 = Path(lock.plan["study2"]["run_root"]) / MAIN / planner / "localization"
        same = [l["localization_query"] == _read(study2 / f"{_key(l['sample_id'])}.json").get("localization_query") for l in localizations if l["state"] == "success"]
        out |= {"reasoning_chars_median": texts[len(texts) // 2], "empty_reasoning": sum(t == 0 for t in texts), "query_matches_study2": sum(same) / max(1, len(same))}
    return out


def analyze_part_b(lock: Lock, run_root: Path) -> dict | None:
    """Florence rows paired with Luna's Study 2 grounder-independent rows and its Qwen2.5-VL selected crop."""
    study2_rows = collect_results(lock.study2, Path(lock.plan["study2"]["run_root"]))
    root = Path(run_root) / "b" / MAIN / f"{PLANNER}@{GROUNDER}"
    items = {r["sample_id"]: r for r in lock.study2.manifest}
    florence = []
    for sample_id in items:
        paths = [root / "results" / _key(sample_id) / f"{c}.json" for c in GROUNDED_CONDITIONS]
        if not all(p.exists() for p in paths):
            return None
        florence += [_read(p) for p in paths]
    localization = {s: _read(root / "localization" / f"{_key(s)}.json") for s in items}
    out = {}
    for b_index, benchmark in enumerate(sorted({r["benchmark"] for r in items.values()})):
        luna = [r for r in study2_rows if (r["planner"], r["grounder"], r["benchmark"]) == (PLANNER, "qwen25", benchmark)]
        shared = [r for r in luna if r["condition"] not in GROUNDED_CONDITIONS]
        cell = shared + [r for r in florence if r["benchmark"] == benchmark]
        seed = BOOTSTRAP_SEED + 100 * (b_index + 1)
        h24 = _family(cell, ((SELECTED, FULL), (SELECTED, SHIFTED), (SELECTED, BLACK)), seed)
        if all(c and _meets_support(c) for c in h24):
            decision = "supported"
        elif any(c and c["difference"] <= 0 and c["ci95"][1] <= 0 for c in h24):
            decision = "falsified"
        else:
            decision = "inconclusive"
        both = [{**r, "condition": f"qwen25:{SELECTED}"} for r in luna if r["condition"] == SELECTED] + [
            {**r, "condition": f"{GROUNDER}:{SELECTED}"} for r in florence if r["benchmark"] == benchmark and r["condition"] == SELECTED
        ]
        ids = [s for s, i in items.items() if i["benchmark"] == benchmark]
        ious = sorted(iou(tuple(localization[s]["bbox"]), gt_box(items[s])) for s in ids if localization[s]["state"] == "success")
        hit = {s for s in ids if localization[s]["state"] == "success" and iou(tuple(localization[s]["bbox"]), gt_box(items[s])) >= 0.1}
        miss = {s for s in ids if localization[s]["state"] == "success"} - hit
        out[benchmark] = {
            "accuracy": {c: sum(r["correct"] for r in cell if r["condition"] == c) / sum(r["condition"] == c for r in cell) for c in sorted({r["condition"] for r in cell})},
            "H24": h24,
            "decision": decision,
            "florence_minus_qwen25_selected": _maybe_contrast(both, f"{GROUNDER}:{SELECTED}", f"qwen25:{SELECTED}", seed + 10),
            "bbox_only_minus_direct": _maybe_contrast(cell, "bbox_only", DIRECT, seed + 11),
            "label_only_minus_direct": _maybe_contrast(cell, "label_only", DIRECT, seed + 12),
            "oracle_minus_selected_by_iou": {
                "iou_lt_0.1": _maybe_contrast([r for r in cell if r["sample_id"] in miss], ORACLE, SELECTED, seed + 13),
                "iou_ge_0.1": _maybe_contrast([r for r in cell if r["sample_id"] in hit], ORACLE, SELECTED, seed + 14),
            },
            "localization_failures": len(ids) - len(ious),
            "selected_gt_iou_median": ious[len(ious) // 2] if ious else None,
            "iou_lt_0.1_rate": len(miss) / max(1, len(hit) + len(miss)),
            "label_equals_query": sum(
                localization[s]["detector_label"].lower().strip(" .") == localization[s]["localization_query"].lower().strip(" .") for s in ids if localization[s]["state"] == "success"
            )
            / max(1, len(ious)),
        }
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Study 2b: reasoning scaffold and non-Qwen grounder")
    commands = parser.add_subparsers(dest="command", required=True)
    lock_parser = commands.add_parser("lock")
    for flag in ("--study2-lock-dir", "--study2-run-root", "--prereg", "--output-dir"):
        lock_parser.add_argument(flag, required=True, type=Path)
    lock_parser.add_argument("--study2-lock-digest", required=True)
    for name in ("amend", "run", "gate", "analyze"):
        sub = commands.add_parser(name)
        sub.add_argument("--lock-dir", required=True, type=Path)
        sub.add_argument("--lock-digest", required=True)
        sub.add_argument("--amendment-dir", type=Path, help="Part (a′) amendment lock")
        sub.add_argument("--amendment-digest")
        sub.add_argument("--output-dir", required=True, type=Path)
        if name == "amend":
            sub.add_argument("--prereg", required=True, type=Path)
        if name in ("run", "gate"):
            sub.add_argument("--part", required=True, choices=("a", "a2", "b"))
        if name == "run":
            sub.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "lock":
        digest = write_lock(args.output_dir, args.study2_lock_dir, args.study2_lock_digest, args.study2_run_root, args.prereg)
        print(f"Study 2b lock -> {args.output_dir}\nlock digest: {digest}")
        return 0
    if args.command == "amend":
        digest = write_amendment(args.amendment_dir, load_lock(args.lock_dir, args.lock_digest), args.prereg)
        print(f"Study 2b Part (a′) amendment -> {args.amendment_dir}\namendment digest: {digest}")
        return 0
    amendment = (args.amendment_dir, args.amendment_digest) if args.amendment_dir else None
    lock = load_lock(args.lock_dir, args.lock_digest, amendment)
    run_root = Path(args.output_dir).resolve()
    if args.command == "gate":
        gate = check_smoke(lock, run_root, args.part)
        atomic_write_json(run_root / f"smoke_gate_{args.part}.json", gate)
        print(json.dumps({"passed": gate["passed"], "errors": gate["errors"]}, indent=2))
        return 0 if gate["passed"] else 1
    if args.command == "analyze":
        result = {
            "schema": "aidan_vision.study2b_analysis.v1",
            "part_a": analyze_reasoning(lock, run_root, "a"),
            "part_a2": analyze_reasoning(lock, run_root, "a2"),
            "part_b": analyze_part_b(lock, run_root),
        }
        atomic_write_json(run_root / "analysis.json", result)
        print(f"analysis written to {run_root / 'analysis.json'}: " + ", ".join(f"{k} {'done' if v else 'pending'}" for k, v in result.items() if k != "schema"))
        return 0
    phase = SMOKE if args.smoke else MAIN
    if not args.smoke:
        gate_path = run_root / f"smoke_gate_{args.part}.json"
        gate = _read(gate_path) if gate_path.exists() else {}
        if gate.get("passed") is not True or gate.get("implementation_sha256") != implementation_sha():
            raise SystemExit("main runs need a passing smoke gate for this implementation")
    atomic_write_json(
        run_root / "run_headers" / f"{phase}_{args.part}_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}.json",
        {"lock_digest": lock.digest, "implementation_sha256": implementation_sha(), "provenance": _provenance(sys.argv[1:])},
    )
    luna = lock.study2.planners[PLANNER]
    if args.part in ("a", "a2"):
        spec = lock.plan[f"part_{args.part}"]
        ids = set(spec["smoke_ids"] if args.smoke else spec["sample_ids"])
        rows = [r for r in lock.study2.manifest if r["sample_id"] in ids]
        chat = reasoning_chat(luna) if args.part == "a" else qwen_chat(lock.study2.planners[QWEN])
        ReasoningRunner(lock, args.part, run_root / args.part, phase, chat).execute(rows)
    else:
        ids = set(lock.plan["part_b"]["smoke_ids"]) if args.smoke else {r["sample_id"] for r in lock.study2.manifest}
        rows = [r for r in lock.study2.manifest if r["sample_id"] in ids]
        part_b_runner(lock, run_root / "b", phase, openai_chat(luna), FlorenceGrounder).execute(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
