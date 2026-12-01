"""Frozen-history image replay on unobserved V*Bench rows.

Every replay condition sends the same answer history -- question and base image, a
redacted `extract_roi_single_pass` call, the generic tool text -- and changes only the
image returned as tool evidence. Registered in
TEMP-context-visual-reasoning-prereg/pre-registration-frozen-replay.md (amended 2026-10-25).

Stages: `lock` (no model access) -> `run --smoke` -> `run` (localize all rows, lock replay
images, then answer) -> analysis once every attempt is terminal.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import itertools
import json
import random
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Callable, Sequence

from PIL import Image

from ..agent import BASELINE_PROMPT, RUN_TAG_HEADER, SINGLE_PASS_PROMPT
from ..model_lock import (
    AGENT_BASE_URL,
    AGENT_MAX_TOKENS,
    AGENT_MODEL_NAME,
    AGENT_TIMEOUT_SECONDS,
    DETECTOR_REPOSITORY,
    DETECTOR_REVISION,
)
from ..request_audit import load_audit_records, load_response_records
from ..roi import BBox, crop_roi, encode_image_b64
from ..vlm import VLM, create_vlm
from .frozen_replay_analysis import (
    BLACK,
    CONDITIONS,
    DIRECT,
    FULL,
    SELECTED,
    SHIFTED,
    analyze_frozen_replay,
)
from .probe_run import atomic_write_json, collect_provenance, sha256_file
from .probe_score import score_leading_option

PRIMARY_ROWS = range(30, 115)
SECONDARY_ROWS = range(115, 191)
SMOKE_ROWS = (0, 1)
STRATUM_CATEGORY = {"primary": "direct_attributes", "secondary": "relative_position"}
REPLAY_CONDITIONS = (SELECTED, FULL, SHIFTED, BLACK)
SHIFT_SEED = 20260810
ORDER_SEED = 20260811
MAX_SHIFT_IOU = 0.10
SHIFT_GRID_STEPS = 32
# 161 holdout rows x (1 localization + 4 replays + 1 direct) + 2 smoke rows x 6.
ANSWER_CALL_CAP = 978
DETECTOR_CALL_CAP = 163
MAX_CONSECUTIVE_ERRORS = 3

TOOL_NAME = "extract_roi_single_pass"
TOOL_CALL_ID = "call_replay"
TOOL_TEXT = "ROI image returned."
ROI_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": "Extract a zoomed-in region of interest from the image.",
        "parameters": {
            "additionalProperties": False,
            "properties": {
                "prompt": {
                    "description": "Describe the specific region to extract.",
                    "title": "Prompt",
                    "type": "string",
                }
            },
            "required": ["prompt"],
            "title": "extract_roi_single_pass_args",
            "type": "object",
        },
        "strict": True,
    },
}

Chat = Callable[[dict, str], dict]


# ── Geometry ─────────────────────────────────────────────────────────────────


def iou(a: BBox, b: BBox) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union else 0.0


def shifted_bbox(image_size: tuple[int, int], selected: BBox, rng: random.Random) -> BBox | None:
    """Same-size box minimizing overlap with `selected`; None when no placement has IoU <= 0.10."""
    width, height = image_size
    w, h = selected[2] - selected[0], selected[3] - selected[1]
    xs = sorted({round(i * (width - w) / SHIFT_GRID_STEPS) for i in range(SHIFT_GRID_STEPS + 1)})
    ys = sorted({round(i * (height - h) / SHIFT_GRID_STEPS) for i in range(SHIFT_GRID_STEPS + 1)})
    scored = [(iou((x, y, x + w, y + h), selected), (x, y, x + w, y + h)) for x in xs for y in ys]
    best = min(score for score, _ in scored)
    if best > MAX_SHIFT_IOU:
        return None
    return rng.choice([box for score, box in scored if score == best])


def letterbox(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Aspect-preserving resize onto a black canvas of exactly `size`."""
    scale = min(size[0] / image.width, size[1] / image.height)
    resized = image.convert("RGB").resize(
        (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
        Image.Resampling.LANCZOS,
    )
    canvas = Image.new("RGB", size, (0, 0, 0))
    canvas.paste(resized, ((size[0] - resized.width) // 2, (size[1] - resized.height) // 2))
    return canvas


def build_replay_images(
    base: Image.Image,
    selected_crop: Image.Image,
    shifted_source: Image.Image | None,
) -> dict[str, Image.Image | None]:
    """All replay images at the selected crop's dimensions; shifted is None if unavailable."""
    size = selected_crop.size
    shifted = None
    if shifted_source is not None:
        shifted = shifted_source.convert("RGB")
        if shifted.size != size:
            shifted = letterbox(shifted, size)
    return {
        SELECTED: selected_crop.convert("RGB"),
        FULL: letterbox(base, size),
        SHIFTED: shifted,
        BLACK: Image.new("RGB", size, (0, 0, 0)),
    }


# ── Requests ─────────────────────────────────────────────────────────────────


def _png_data_url(path: Path) -> str:
    return f"data:image/png;base64,{base64.b64encode(Path(path).read_bytes()).decode()}"


def _question_messages(row: dict, system_prompt: str) -> list[dict]:
    # Matches run_oas: the original image bytes under an image/png data URL.
    image_url = f"data:image/png;base64,{encode_image_b64(row['image_path'])}"
    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": row["question"]},
                {"type": "image_url", "image_url": {"url": image_url, "detail": "auto"}},
            ],
        },
    ]


def localization_request(row: dict) -> dict:
    return _request(_question_messages(row, SINGLE_PASS_PROMPT), tools=True)


def replay_request(row: dict, replay_image: Path) -> dict:
    messages = [
        *_question_messages(row, SINGLE_PASS_PROMPT),
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": TOOL_CALL_ID,
                    "type": "function",
                    "function": {"name": TOOL_NAME, "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": TOOL_CALL_ID,
            "content": [{"type": "text", "text": TOOL_TEXT}],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": _png_data_url(replay_image), "detail": "auto"},
                }
            ],
        },
    ]
    return _request(messages, tools=True)


def direct_request(row: dict) -> dict:
    return _request(_question_messages(row, BASELINE_PROMPT), tools=False)


def _request(messages: list[dict], *, tools: bool) -> dict:
    request = {
        "model": AGENT_MODEL_NAME,
        "messages": messages,
        "max_tokens": AGENT_MAX_TOKENS,
        "parallel_tool_calls": False,
        "reasoning_effort": "medium",
    }
    if tools:
        request["tools"] = [ROI_TOOL_SCHEMA]
    return request


def openai_chat(base_url: str = AGENT_BASE_URL) -> Chat:
    from openai import OpenAI

    client = OpenAI(
        base_url=base_url, api_key="local", max_retries=0, timeout=AGENT_TIMEOUT_SECONDS
    )

    def chat(request: dict, run_tag: str) -> dict:
        response = client.chat.completions.create(
            **request, extra_headers={RUN_TAG_HEADER: run_tag}
        )
        return response.choices[0].message.model_dump()

    return chat


# ── Audit checks ─────────────────────────────────────────────────────────────


def _image_sha(part: dict) -> str | None:
    url = part.get("image_url", {}).get("url")
    return url.get("sha256") if isinstance(url, dict) else None


def check_request_audit(
    payload: dict, row: dict, condition: str, replay_sha: str | None
) -> list[str]:
    """Verify the audited request is exactly the registered history for its condition."""
    errors: list[str] = []
    messages = payload.get("messages", [])
    roles = [message.get("role") for message in messages]
    expected_roles = (
        ["system", "user"]
        if condition == DIRECT
        else ["system", "user", "assistant", "tool", "user"]
    )
    if roles != expected_roles:
        return [f"roles {roles} != {expected_roles}"]
    if payload.get("parallel_tool_calls") is not False:
        errors.append("parallel_tool_calls was not explicitly false")
    system = BASELINE_PROMPT if condition == DIRECT else SINGLE_PASS_PROMPT
    if messages[0].get("content") != system:
        errors.append("system prompt differs from registration")
    question_parts = messages[1].get("content", [])
    if [p.get("text") for p in question_parts if p.get("type") == "text"] != [row["question"]]:
        errors.append("question text differs from manifest")
    if [_image_sha(p) for p in question_parts if p.get("type") == "image_url"] != [
        row["image_sha256"]
    ]:
        errors.append("base image differs from manifest")
    tool_names = [tool["function"]["name"] for tool in payload.get("tools", [])]
    if tool_names != ([] if condition == DIRECT else [TOOL_NAME]):
        errors.append(f"tools {tool_names} differ from registration")
    if condition == DIRECT:
        return errors

    assistant, tool, evidence = messages[2], messages[3], messages[4]
    calls = assistant.get("tool_calls", [])
    if assistant.get("content") is not None or len(calls) != 1:
        errors.append("assistant turn is not a single bare tool call")
    elif calls[0]["function"] != {"name": TOOL_NAME, "arguments": "{}"}:
        errors.append("tool call is not the redacted registered call")
    if tool.get("content") != [{"type": "text", "text": TOOL_TEXT}]:
        errors.append("tool text is not exactly the registered generic text")
    shas = [_image_sha(p) for p in evidence.get("content", [])]
    if shas != [replay_sha]:
        errors.append("replay image differs from the locked replay image")
    return errors


# ── Lock ─────────────────────────────────────────────────────────────────────


def stratum_for(row_index: int) -> str | None:
    if row_index in SMOKE_ROWS:
        return "smoke"
    if row_index in PRIMARY_ROWS:
        return "primary"
    if row_index in SECONDARY_ROWS:
        return "secondary"
    return None


def select_rows(vstar_rows: list[dict]) -> list[dict]:
    """Smoke rows plus all unobserved holdout rows, with registered category checks."""
    selected = []
    for row in vstar_rows:
        stratum = stratum_for(row["row_index"])
        if stratum is None:
            continue
        if stratum in STRATUM_CATEGORY and row["category"] != STRATUM_CATEGORY[stratum]:
            raise ValueError(
                f"{row['sample_id']}: category {row['category']!r} != {STRATUM_CATEGORY[stratum]!r}"
            )
        selected.append({**row, "stratum": stratum})
    counts = {
        s: sum(r["stratum"] == s for r in selected) for s in ("smoke", "primary", "secondary")
    }
    expected = {
        "smoke": len(SMOKE_ROWS),
        "primary": len(PRIMARY_ROWS),
        "secondary": len(SECONDARY_ROWS),
    }
    if counts != expected:
        raise ValueError(f"stratum counts {counts} != {expected}")
    return selected


def condition_orders(sample_ids: Sequence[str]) -> dict[str, list[str]]:
    """Cycle a seeded shuffle of all condition permutations so positions stay balanced."""
    permutations = list(itertools.permutations(CONDITIONS))
    random.Random(ORDER_SEED).shuffle(permutations)
    return {
        sample_id: list(permutations[i % len(permutations)])
        for i, sample_id in enumerate(sample_ids)
    }


def _image_inventory(rows: list[dict]) -> str:
    inventory = hashlib.sha256()
    for row in rows:
        inventory.update(f"{row['sample_id']}\0{sha256_file(Path(row['image_path']))}\n".encode())
    return inventory.hexdigest()


def write_lock(lock_dir: Path, rows: list[dict], dataset_revision: str | None) -> str:
    """Persist the manifest, plan, and their hashes; return the lock digest. No model access."""
    lock_dir = Path(lock_dir)
    if (lock_dir / "lock.json").exists():
        raise FileExistsError(f"lock already exists: {lock_dir}")
    manifest = [{**row, "image_sha256": sha256_file(Path(row["image_path"]))} for row in rows]
    plan = {
        "schema": "aidan_vision.frozen_replay_plan.v1",
        "dataset_revision": dataset_revision,
        "conditions": list(CONDITIONS),
        "condition_order": condition_orders([row["sample_id"] for row in manifest]),
        "seeds": {"shift": SHIFT_SEED, "order": ORDER_SEED, "bootstrap": 20260812},
        "caps": {"answer_model_calls": ANSWER_CALL_CAP, "detector_calls": DETECTOR_CALL_CAP},
        "max_shift_iou": MAX_SHIFT_IOU,
        "models": {
            "agent": AGENT_MODEL_NAME,
            "agent_max_tokens": AGENT_MAX_TOKENS,
            "detector": DETECTOR_REPOSITORY,
            "detector_revision": DETECTOR_REVISION,
        },
        "prompts_sha256": {
            "single_pass": hashlib.sha256(SINGLE_PASS_PROMPT.encode()).hexdigest(),
            "baseline": hashlib.sha256(BASELINE_PROMPT.encode()).hexdigest(),
        },
        "tool_schema": ROI_TOOL_SCHEMA,
        "tool_text": TOOL_TEXT,
    }
    atomic_write_json(lock_dir / "manifest.json", manifest)
    atomic_write_json(lock_dir / "plan.json", plan)
    lock = {
        "manifest_sha256": sha256_file(lock_dir / "manifest.json"),
        "plan_sha256": sha256_file(lock_dir / "plan.json"),
        "image_inventory_sha256": _image_inventory(manifest),
        "model_calls_started": False,
    }
    atomic_write_json(lock_dir / "lock.json", lock)
    return sha256_file(lock_dir / "lock.json")


@dataclass(frozen=True)
class Lock:
    lock_dir: Path
    digest: str
    manifest: list[dict]
    plan: dict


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
        "image_inventory_sha256": _image_inventory(manifest),
    }
    for key, value in observed.items():
        if lock[key] != value:
            raise ValueError(f"{key} {value} != locked {lock[key]}")
    return Lock(lock_dir, digest, manifest, json.loads((lock_dir / "plan.json").read_text()))


# ── Execution ────────────────────────────────────────────────────────────────


def _key(sample_id: str) -> str:
    return sample_id.replace(":", "_")


def _read(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def observed_calls(run_root: Path) -> tuple[int, int]:
    """Answer-model and detector calls attempted so far, from persisted artifacts."""
    answer = detector = 0
    for path in Path(run_root).glob("localization/*.json"):
        record = _read(path)
        answer += record["answer_calls"]
        detector += record["detector_calls"]
    for path in Path(run_root).glob("results/*/*.json"):
        answer += _read(path)["answer_calls"]
    return answer, detector


class Replayer:
    def __init__(
        self,
        lock: Lock,
        run_root: Path,
        audit_root: Path,
        chat: Chat,
        detector_factory: Callable[[], VLM],
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.lock = lock
        self.run_root = Path(run_root).resolve()
        self.audit_root = Path(audit_root).resolve()
        self.chat = chat
        self.detector_factory = detector_factory
        self.clock = clock
        self._detector: VLM | None = None

    def _check_caps(self, answer_calls: int, detector_calls: int = 0) -> None:
        answer, detector = observed_calls(self.run_root)
        if answer + answer_calls > ANSWER_CALL_CAP or detector + detector_calls > DETECTOR_CALL_CAP:
            raise RuntimeError(f"compute cap reached: answer={answer}, detector={detector}")

    def _audited(self, run_tag: str) -> tuple[dict, dict | None]:
        requests = load_audit_records(self.audit_root, run_tag)
        responses = load_response_records(self.audit_root, run_tag)
        if len(requests) != 1:
            raise RuntimeError(f"{run_tag}: expected one audited request, found {len(requests)}")
        return requests[0], (responses[0]["outcome"] if len(responses) == 1 else None)

    # Localization: one policy turn and one detector call per row.

    def localize(self, row: dict) -> None:
        path = self.run_root / "localization" / f"{_key(row['sample_id'])}.json"
        if path.exists():
            return
        self._check_caps(1, 1)
        run_tag = f"frozen:{row['sample_id']}::localize"
        record = {
            "sample_id": row["sample_id"],
            "stratum": row["stratum"],
            "run_tag": run_tag,
            "answer_calls": 0,
            "detector_calls": 0,
        }
        started = self.clock()
        try:
            record["answer_calls"] = 1
            message = self.chat(localization_request(row), run_tag)
            _, record["server_outcome"] = self._audited(run_tag)
            calls = message.get("tool_calls") or []
            if len(calls) != 1 or calls[0]["function"]["name"] != TOOL_NAME:
                raise RuntimeError(f"policy issued {len(calls)} registered tool calls")
            query = json.loads(calls[0]["function"]["arguments"]).get("prompt")
            if not isinstance(query, str) or not query.strip():
                raise RuntimeError("policy tool call has no localization prompt")
            if self._detector is None:
                self._detector = self.detector_factory()
            record["detector_calls"] = 1
            result = self._detector.detect_roi(row["image_path"], query, None)
            crop_path = self.run_root / "replay" / _key(row["sample_id"]) / "detector_crop.png"
            crop_path.parent.mkdir(parents=True, exist_ok=True)
            result.crop.save(crop_path, format="PNG")
            record.update(
                state="success",
                localization_query=query,
                detector_label=result.label,
                bbox=list(result.bbox),
                image_size=list(Image.open(row["image_path"]).size),
                crop_size=list(result.crop.size),
            )
        except Exception as error:
            record.update(
                state="error",
                error_type=type(error).__name__,
                error_message=str(error),
                traceback=traceback.format_exc(),
            )
        record["elapsed_seconds"] = self.clock() - started
        atomic_write_json(path, record)

    def lock_replays(self, rows: list[dict]) -> None:
        """Build and hash every replay image before any answer call (shift fallback needs all rows)."""
        localizations = {
            r["sample_id"]: _read(self.run_root / "localization" / f"{_key(r['sample_id'])}.json")
            for r in rows
        }
        crops = {
            s: self.run_root / "replay" / _key(s) / "detector_crop.png"
            for s, loc in localizations.items()
            if loc["state"] == "success"
        }
        for index, row in enumerate(rows):
            sample_id = row["sample_id"]
            path = self.run_root / "replay" / _key(sample_id) / "replay.json"
            if path.exists() or sample_id not in crops:
                continue
            base = Image.open(row["image_path"])
            bbox = tuple(localizations[sample_id]["bbox"])
            shift = shifted_bbox(base.size, bbox, random.Random(f"{SHIFT_SEED}:{sample_id}"))
            record = {
                "sample_id": sample_id,
                "shift_bbox": list(shift) if shift else None,
                "shift_fallback_from": None,
            }
            if shift is not None:
                record["shift_iou"] = iou(shift, bbox)
                shifted_source = crop_roi(base, shift)
            else:
                donor = self._fallback_donor(rows, index, crops)
                record["shift_fallback_from"] = donor
                shifted_source = Image.open(crops[donor]) if donor else None
            selected_crop = Image.open(crops[sample_id])
            images = build_replay_images(base, selected_crop, shifted_source)
            record["shift_letterboxed"] = (
                shifted_source is not None and shifted_source.size != selected_crop.size
            )
            record["images"] = {}
            for condition, image in images.items():
                if image is None:
                    continue
                image_path = path.parent / f"{condition}.png"
                image.save(image_path, format="PNG")
                record["images"][condition] = {
                    "path": image_path.name,
                    "sha256": sha256_file(image_path),
                    "size": list(image.size),
                }
            atomic_write_json(path, record)

    @staticmethod
    def _fallback_donor(rows: list[dict], index: int, crops: dict[str, Path]) -> str | None:
        """Next row of the same category in fixed cyclic order that has a selected crop."""
        category = rows[index]["category"]
        cycle = [r["sample_id"] for r in rows if r["category"] == category]
        start = cycle.index(rows[index]["sample_id"])
        for offset in range(1, len(cycle)):
            donor = cycle[(start + offset) % len(cycle)]
            if donor in crops:
                return donor
        return None

    # Answers: one deterministic continuation per (row, condition).

    def answer(self, row: dict, condition: str) -> dict:
        path = self.run_root / "results" / _key(row["sample_id"]) / f"{condition}.json"
        if path.exists():
            return _read(path)
        run_tag = f"frozen:{row['sample_id']}::{condition}"
        record = {
            "sample_id": row["sample_id"],
            "stratum": row["stratum"],
            "category": row["category"],
            "condition": condition,
            "run_tag": run_tag,
            "answer_calls": 0,
        }
        replay_sha = None
        request = direct_request(row)
        if condition != DIRECT:
            replay_path = self.run_root / "replay" / _key(row["sample_id"]) / "replay.json"
            image = _read(replay_path)["images"].get(condition) if replay_path.exists() else None
            if image is None:
                # Intention-to-treat: a failed localization or shift construction scores incorrect.
                record.update(
                    failure="replay_unavailable",
                    **score_leading_option("", row["answer_label"]).to_dict(),
                )
                atomic_write_json(path, record)
                return record
            replay_sha = image["sha256"]
            request = replay_request(row, replay_path.parent / image["path"])
        self._check_caps(1)
        started = self.clock()
        try:
            record["answer_calls"] = 1
            message = self.chat(request, run_tag)
            audited, record["server_outcome"] = self._audited(run_tag)
            errors = check_request_audit(audited["payload"], row, condition, replay_sha)
            if errors:
                raise RuntimeError("; ".join(errors))
            record["emitted_tool_call"] = bool(message.get("tool_calls"))
            content = "" if record["emitted_tool_call"] else (message.get("content") or "")
            record.update(**score_leading_option(content, row["answer_label"]).to_dict())
        except Exception as error:
            record.update(
                failure="answer_error",
                error_type=type(error).__name__,
                error_message=str(error),
                traceback=traceback.format_exc(),
                **score_leading_option("", row["answer_label"]).to_dict(),
            )
        record["elapsed_seconds"] = self.clock() - started
        atomic_write_json(path, record)
        return record

    def execute(self, rows: list[dict]) -> None:
        consecutive = 0
        for row in rows:
            self.localize(row)
            failed = (
                _read(self.run_root / "localization" / f"{_key(row['sample_id'])}.json")["state"]
                == "error"
            )
            consecutive = consecutive + 1 if failed else 0
            if consecutive >= MAX_CONSECUTIVE_ERRORS:
                raise RuntimeError(f"stopped after {consecutive} consecutive localization errors")
        release = getattr(self._detector, "release", None)
        if release is not None:
            release()
        self._detector = None
        self.lock_replays(rows)
        consecutive = 0
        for row in rows:
            for condition in self.lock.plan["condition_order"][row["sample_id"]]:
                failed = self.answer(row, condition).get("failure") == "answer_error"
                consecutive = consecutive + 1 if failed else 0
                if consecutive >= MAX_CONSECUTIVE_ERRORS:
                    raise RuntimeError(f"stopped after {consecutive} consecutive answer errors")


# ── Gates and CLI ────────────────────────────────────────────────────────────


def implementation_hashes() -> dict[str, str]:
    package = Path(__file__).resolve().parents[1]
    files = [
        "benchmarks/frozen_replay.py",
        "benchmarks/frozen_replay_analysis.py",
        "benchmarks/probe_analysis.py",
        "benchmarks/probe_score.py",
        "agent.py",
        "model_lock.py",
        "request_audit.py",
        "roi.py",
        "server_protocol.py",
        "vlm/local.py",
    ]
    hashes = {name: sha256_file(package / name) for name in files}
    hashes["gemma_server.py"] = sha256_file(package.parent / "gemma_server.py")
    return hashes


def check_smoke_gate(run_root: Path, rows: list[dict]) -> dict:
    """Operational checks on the smoke rows; prediction correctness is not a criterion."""
    run_root = Path(run_root)
    errors: list[str] = []
    for row in rows:
        sid = row["sample_id"]
        localization = _read(run_root / "localization" / f"{_key(sid)}.json")
        if localization["state"] != "success" or (
            localization["answer_calls"],
            localization["detector_calls"],
        ) != (1, 1):
            errors.append(
                f"{sid}: localization did not succeed with one policy call and one detector call"
            )
            continue
        if localization.get("server_outcome") is None:
            errors.append(f"{sid}: no response audit for localization")
        replay = _read(run_root / "replay" / _key(sid) / "replay.json")
        sizes = {tuple(image["size"]) for image in replay["images"].values()}
        if set(replay["images"]) != set(REPLAY_CONDITIONS) or len(sizes) != 1:
            errors.append(f"{sid}: replay images missing or dimensions differ: {sizes}")
        if replay["shift_bbox"] is not None and replay["shift_iou"] > MAX_SHIFT_IOU:
            errors.append(f"{sid}: shifted crop IoU {replay['shift_iou']} exceeds bound")
        black = Image.open(run_root / "replay" / _key(sid) / f"{BLACK}.png")
        if black.getextrema() != ((0, 0), (0, 0), (0, 0)):
            errors.append(f"{sid}: black crop is not black")
        for condition in CONDITIONS:
            result = _read(run_root / "results" / _key(sid) / f"{condition}.json")
            if result.get("failure"):
                errors.append(
                    f"{sid}/{condition}: {result['failure']}: {result.get('error_message', '')}"
                )
            outcome = result.get("server_outcome")
            if outcome is None:
                errors.append(f"{sid}/{condition}: no response audit")
            elif outcome["content_has_thought_marker"]:
                errors.append(f"{sid}/{condition}: thought-channel leakage in content")
    answer, detector = observed_calls(run_root)
    if (answer, detector) != (len(rows) * (1 + len(CONDITIONS)), len(rows)):
        errors.append(f"smoke call counts answer={answer}, detector={detector}")
    return {
        "schema": "aidan_vision.frozen_replay_smoke_gate.v1",
        "sample_ids": [row["sample_id"] for row in rows],
        "passed": not errors,
        "errors": errors,
        "prediction_correctness_required": False,
        "implementation_hashes": implementation_hashes(),
    }


def collect_results(run_root: Path, rows: list[dict]) -> list[dict] | None:
    """All result rows once every holdout attempt is terminal; None before then."""
    paths = [
        Path(run_root) / "results" / _key(r["sample_id"]) / f"{c}.json"
        for r in rows
        for c in CONDITIONS
    ]
    return [_read(path) for path in paths] if all(path.exists() for path in paths) else None


def _lock_command(args: argparse.Namespace) -> int:
    from huggingface_hub import HfApi

    from .vision_probe_manifest import VSTAR_DATASET, build_manifest_from_vstar

    lock_dir = Path(args.output_dir).resolve()
    rows = select_rows(build_manifest_from_vstar(image_cache=lock_dir / "images"))
    digest = write_lock(lock_dir, rows, HfApi().dataset_info(VSTAR_DATASET).sha)
    print(f"Frozen-replay lock: {len(rows)} rows -> {lock_dir}\nlock digest: {digest}")
    return 0


def _run_command(
    args: argparse.Namespace, chat: Chat | None, detector_factory: Callable[[], VLM] | None
) -> int:
    lock = load_lock(args.lock_dir, args.lock_digest)
    run_root = Path(args.output_dir).resolve()
    audit_root = run_root / "request_audit"
    smoke_rows = [row for row in lock.manifest if row["stratum"] == "smoke"]
    holdout_rows = [row for row in lock.manifest if row["stratum"] != "smoke"]
    hashes = implementation_hashes()
    run_root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        run_root / ("run_header_smoke.json" if args.smoke else "run_header.json"),
        {
            "schema": "aidan_vision.frozen_replay_header.v1",
            "created_at": datetime.now(UTC).isoformat(),
            "lock_dir": str(lock.lock_dir),
            "lock_digest": lock.digest,
            "smoke": args.smoke,
            "dry_run": args.dry_run,
            "implementation_hashes": hashes,
            "provenance": collect_provenance(sys.argv[1:]),
        },
    )
    if args.dry_run:
        print(
            f"Dry run validated lock {lock.digest} ({len(holdout_rows)} holdout rows); no model calls started."
        )
        return 0

    smoke_path = run_root / "smoke_gate.json"
    if not args.smoke:
        gate = _read(smoke_path) if smoke_path.exists() else {}
        if gate.get("passed") is not True or gate.get("implementation_hashes") != hashes:
            raise SystemExit(
                f"full execution requires a passing smoke gate for this implementation at {smoke_path}"
            )

    replayer = Replayer(
        lock,
        run_root,
        audit_root,
        chat or openai_chat(),
        detector_factory
        or (
            lambda: create_vlm(
                "local", DETECTOR_REPOSITORY, revision=DETECTOR_REVISION, local_files_only=True
            )
        ),
    )
    rows = smoke_rows if args.smoke else holdout_rows
    replayer.execute(rows)
    if args.smoke:
        gate = check_smoke_gate(run_root, rows)
        atomic_write_json(smoke_path, gate)
        print(json.dumps({"smoke_passed": gate["passed"], "errors": gate["errors"]}, indent=2))
        return 0 if gate["passed"] else 1

    results = collect_results(run_root, holdout_rows)
    if results is None:
        return 1
    atomic_write_json(run_root / "analysis.json", analyze_frozen_replay(results))
    print(
        f"All {len(results)} holdout attempts terminal; analysis written to {run_root / 'analysis.json'}"
    )
    return 0


def main(
    argv: Sequence[str] | None = None,
    *,
    chat: Chat | None = None,
    detector_factory: Callable[[], VLM] | None = None,
) -> int:
    parser = argparse.ArgumentParser(
        description="Frozen-history image replay on unobserved V*Bench rows"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    lock_parser = commands.add_parser("lock", help="build the dry lock; no model access")
    lock_parser.add_argument("--output-dir", required=True, type=Path)
    run_parser = commands.add_parser("run", help="smoke or full execution against a reviewed lock")
    run_parser.add_argument("--lock-dir", required=True, type=Path)
    run_parser.add_argument("--lock-digest", required=True)
    run_parser.add_argument("--output-dir", required=True, type=Path)
    mode = run_parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "lock":
        return _lock_command(args)
    return _run_command(args, chat, detector_factory)


if __name__ == "__main__":
    raise SystemExit(main())
