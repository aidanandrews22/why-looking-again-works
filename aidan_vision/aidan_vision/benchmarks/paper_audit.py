"""Study 2: frozen-history evidence replay on ZoomBench and TreeBench (the paper audit).

Extends the Study 1 runner (frozen_replay.py) to two benchmarks, any number of planners behind
OpenAI-compatible endpoints, one or more pluggable grounders, and the conditions registered in
TEMP-context-visual-reasoning-prereg/pre-registration-paper-audit.md. Models and their caps come
from a JSON config that the lock freezes (see paper_audit_models.example.json).

Stages: `lock` (downloads data; no model access) -> `run --smoke --planner NAME` per planner and
`run --smoke --grounder-alone` -> `gate` -> `run --planner NAME` and `run --grounder-alone`
(resumable; one process each) -> `analyze` once every attempt is terminal.

The first grounder is primary: each planner localizes once (one planner call, one primary grounder
call) and every condition replays that history. Each further grounder answers the same saved
planner query, and only the GROUNDED_CONDITIONS are re-run with its box; the run directory for
planner P under grounder G is `P@G`.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import itertools
import json
import math
import os
import platform
import random
import re
import subprocess
import sys
import time
import traceback
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Callable, Literal, Sequence

from PIL import Image

from ..agent import BASELINE_PROMPT, RUN_TAG_HEADER, SINGLE_PASS_PROMPT
from ..model_lock import AGENT_TIMEOUT_SECONDS
from ..request_audit import (
    RequestAuditWriter,
    load_audit_records,
    load_response_records,
    sanitize_request_payload,
)
from ..roi import BBox, crop_roi
from ..roi_tool_output import build_roi_tool_payload
from ..server_protocol import THOUGHT_MARKERS
from ..vlm import VLM
from .frozen_replay import (
    MAX_SHIFT_IOU,
    ROI_TOOL_SCHEMA,
    TOOL_CALL_ID,
    TOOL_NAME,
    TOOL_TEXT,
    _image_sha,
    iou,
    letterbox,
    shifted_bbox,
)
from .paper_audit_analysis import (
    BLACK,
    CORE_CONDITIONS,
    DIRECT,
    E2E,
    FULL,
    GROUNDED_CONDITIONS,
    GROUNDER,
    IMAGE_CONDITIONS,
    LABEL,
    MULTI_BOX,
    ORACLE,
    REPLAY_CONDITIONS,
    SC3,
    SCAFFOLD,
    SCAFFOLD_CROP,
    SELECTED,
    SHIFTED,
    SINGLE_BOX,
    TILES,
    TREEBENCH,
    ZOOMBENCH,
    analyze_paper_audit,
)
from .probe_run import atomic_write_json, sha256_file


@dataclass(frozen=True)
class DatasetSpec:
    repository: str
    revision_prefix: str
    split: str
    expected_items: int


DATASETS = {
    ZOOMBENCH: DatasetSpec("inclusionAI/ZoomBench", "b788097e", "test", 844),
    TREEBENCH: DatasetSpec("HaochenWang/TreeBench", "a4eb437a", "train", 337),
}
TREEBENCH_EXCLUDED_CATEGORY = "Perception/OCR"  # question rendered into the image (prereg §4)
# ZoomBench's own letter line ends 489 of its 621 MC queries; it is appended to the rest and to
# TreeBench, whose layout has none, because the parser maps no option text (Study 1's rule).
OPTION_INSTRUCTION = "Answer with the option's letter from the given choices."
# Gold label "D" for a two-option question (checked 2026-11-05); excluded before any run.
ZOOMBENCH_INVALID_IDS = frozenset({"2e0304061d079575c689b86916217248"})


def _with_option_instruction(question: str) -> str:
    return question if OPTION_INSTRUCTION in question else f"{question.rstrip()}\n{OPTION_INSTRUCTION}"

PLANNER_MAX_TOKENS = 8192
GROUNDER_ANSWER_MAX_TOKENS = 256
SC_SAMPLES = 3
SC_TEMPERATURE = 0.7
SUBSET_FRACTION = 0.25
SUBSET_SEED = 20261101
SHIFT_SEED = 20261102
ORDER_SEED = 20261103
SC_SEED = 20261104
CAP_SLACK = 0.01  # headroom over the exact plan for disclosed outage re-runs
INPUT_RESERVE_TOKENS = 50_000  # per-call input bound used when reserving dollars
E2E_MAX_TURNS = 2  # localize, then answer; a second tool call ends the run as a failure
MAX_CONSECUTIVE_ERRORS = 3
MIN_VRAM_HEADROOM_MIB = 1024
SKIPPED_TEXT = "[Image output skipped]"  # TextCall's wording (prereg §2, H8)
ANSWER_CONDITIONS = CORE_CONDITIONS + (SCAFFOLD_CROP,)  # E2E runs in the localization stage
# Planner calls per item: localize + replays + direct + self-consistency samples; subset items
# add scaffold_plus_crop and the end-to-end loop.
ITEM_CALLS = 1 + len(REPLAY_CONDITIONS) + 1 + SC_SAMPLES
SUBSET_ITEM_CALLS = 1 + E2E_MAX_TURNS
TILE_GRID = 2  # H10: the full image as a 2x2 grid of zoomed tiles, row-major
SMOKE, MAIN = "smoke", "main"
MEDIA_TYPES = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}

Chat = Callable[[dict, str], dict]
EndToEnd = Callable[[dict, str, VLM, Path], str]


# ── Model config ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class PlannerSpec:
    name: str
    model: str
    api: Literal["chat_completions", "responses"]
    base_url: str | None = None
    api_key_env: str | None = None
    max_tokens_field: str = "max_tokens"
    reasoning_effort: str | None = "medium"
    extra_body: dict = field(default_factory=dict)
    # A local server that writes its own request/response audits (gemma_server.py).
    server_audit: bool = False
    server_max_seq_len: int | None = None
    usd_per_mtok: dict | None = None
    usd_cap: float | None = None
    gpu_hours_cap: float | None = None
    # GPT-6 Luna rejects `temperature`: its SC3 samples use the model's default sampling (no seed).
    supports_temperature: bool = True
    # Luna rejects images over 30,000 patches of PATCH_PX; larger images are downscaled to fit.
    max_image_patches: int | None = None

    def reserve_usd(self, calls: int) -> float:
        if self.usd_per_mtok is None:
            return 0.0
        per_call = (
            INPUT_RESERVE_TOKENS * self.usd_per_mtok["input"]
            + PLANNER_MAX_TOKENS * self.usd_per_mtok["output"]
        ) / 1e6
        return calls * per_call

    def cost_usd(self, usage: dict | None) -> float:
        if self.usd_per_mtok is None or not usage:
            return 0.0
        return (
            usage.get("input_tokens", 0) * self.usd_per_mtok["input"]
            + usage.get("output_tokens", 0) * self.usd_per_mtok["output"]
        ) / 1e6


@dataclass(frozen=True)
class GrounderSpec:
    name: str
    backend: Literal["local", "openai_compatible"]
    model: str
    bbox_convention: Literal["qwen25_absolute", "relative_1000", "absolute"]
    revision: str | None = None
    base_url: str | None = None
    api_key_env: str | None = None
    max_pixels: int | None = None


def load_models(config: dict) -> tuple[list[PlannerSpec], list[GrounderSpec]]:
    """Parse and validate the models config; unknown keys raise TypeError.

    The first grounder is primary. `visual_budget_contrast` names H13's two planners, low budget first.
    """
    planners = [PlannerSpec(**entry) for entry in config["planners"]]
    grounders = [GrounderSpec(**entry) for entry in config["grounders"]]
    errors = []
    for kind, names in (("planner", [p.name for p in planners]), ("grounder", [g.name for g in grounders])):
        if not names or len(set(names)) != len(names) or any("@" in n for n in names):
            errors.append(f"{kind} names must be unique, non-empty and free of '@': {names}")
    contrast = config.get("visual_budget_contrast")
    if contrast is not None and (len(contrast) != 2 or not set(contrast) <= {p.name for p in planners}):
        errors.append(f"visual_budget_contrast must name two planners: {contrast}")
    for p in planners:
        if p.api == "responses" and (p.base_url is not None or p.max_tokens_field != "max_output_tokens"):
            # run_oas reaches the Responses API only through the SDK's default OpenAI provider.
            errors.append(f"{p.name}: responses planners use base_url null and max_output_tokens")
        if p.api == "chat_completions" and not p.base_url:
            errors.append(f"{p.name}: chat_completions planners need base_url")
        if (p.usd_per_mtok is None) != (p.usd_cap is None):
            errors.append(f"{p.name}: usd_per_mtok and usd_cap go together")
        if p.usd_cap is None and p.gpu_hours_cap is None:
            errors.append(f"{p.name}: every planner needs a dollar or GPU-hour cap")
        if p.server_audit and p.server_max_seq_len is None:
            errors.append(f"{p.name}: server_audit planners declare server_max_seq_len")
    for g in grounders:
        if g.backend == "openai_compatible" and (not g.base_url or g.bbox_convention == "qwen25_absolute"):
            errors.append(f"{g.name}: openai_compatible grounders need base_url and a processor-free bbox convention")
    if errors:
        raise ValueError("; ".join(errors))
    return planners, grounders


def grounder_factory(spec: GrounderSpec) -> Callable[[], VLM]:
    def make() -> VLM:
        if spec.backend == "local":
            from ..vlm.local import LocalVLM

            return LocalVLM(
                spec.model,
                revision=spec.revision,
                local_files_only=True,
                max_pixels=spec.max_pixels,
                bbox_convention=spec.bbox_convention,
            )
        from ..vlm.openai_compatible import OpenAICompatibleVLM

        assert spec.base_url is not None  # load_models requires it for this backend
        return OpenAICompatibleVLM(spec.model, spec.base_url, spec.bbox_convention, spec.api_key_env)

    return make


# ── Benchmark items ──────────────────────────────────────────────────────────


def _save_image(stem: Path, data: bytes) -> dict:
    image = Image.open(io.BytesIO(data))
    path = stem.with_suffix(f".{image.format.lower()}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {
        "image_path": str(path.resolve()),
        "image_media_type": MEDIA_TYPES[image.format],
        "image_size": list(image.size),
        "image_sha256": hashlib.sha256(data).hexdigest(),
    }


def _options_from_query(query: str) -> dict[str, str]:
    return {
        m.group(1): m.group(2).strip()
        for m in re.finditer(r"^([A-K])\.\s*(.*)$", query, flags=re.MULTILINE)
    }


# TreeBench options as displayed: letter fields are wrong on items 107, 124, 223, 252 and 330
# (checked 2026-11-05), so letters come from the text the model sees, with mid-line letters.
_DISPLAYED_OPTION = re.compile(r"(?:^|\s)([A-K])\.\s*(.*?)(?=\s+[A-K]\.\s|\s*$)", re.DOTALL)


def treebench_options(record: dict) -> dict[str, str]:
    """Options parsed from the displayed string; the letter fields only when it has no "X." markers (item 286)."""
    shown = {k: v.strip() for k, v in _DISPLAYED_OPTION.findall(record["multi-choice options"].strip())}
    return shown or {k: str(record[k]).strip() for k in "ABCDEFGHIJK" if record.get(k) is not None}


def zoombench_items(records: Sequence[dict], image_dir: Path) -> list[dict]:
    """ZoomBench rows with the image column undecoded ({"bytes": ...})."""
    items = []
    for index, record in enumerate(records):
        if record["id"] in ZOOMBENCH_INVALID_IDS:
            continue
        counting = record["question_type"] == "blank"
        options = {} if counting else _options_from_query(record["query"])
        answer = str(int(record["response"])) if counting else record["response"].strip()
        if not counting and answer not in options:
            raise ValueError(f"zoombench:{index}: answer {answer!r} not among options {sorted(options)}")
        items.append(
            {
                "sample_id": f"{ZOOMBENCH}:{index}",
                "benchmark": ZOOMBENCH,
                "row_index": index,
                "source_id": record["id"],
                "stratum": "counting" if counting else "multiple_choice",
                "category": record["question_type"],
                "question": record["query"] if counting else _with_option_instruction(record["query"]),
                "answer_format": "integer" if counting else "option",
                "answer": answer,
                "option_texts": options,
                "gt_boxes": [record["bbox"]],
                **_save_image(image_dir / f"{ZOOMBENCH}_{index}", record["image"]["bytes"]),
            }
        )
    return items


def treebench_items(records: Sequence[dict], image_dir: Path) -> list[dict]:
    """TreeBench rows (base64 images, JSON-string boxes) minus the OCR-banner items."""
    items = []
    for record in records:
        if record["category"] == TREEBENCH_EXCLUDED_CATEGORY:
            continue
        index = int(record["index"])
        options = treebench_options(record)
        boxes = json.loads(record["target_instances"])
        if record["answer"] not in options:
            raise ValueError(f"treebench:{index}: answer {record['answer']!r} not among options")
        items.append(
            {
                "sample_id": f"{TREEBENCH}:{index}",
                "benchmark": TREEBENCH,
                "row_index": index,
                "source_id": str(index),
                "stratum": SINGLE_BOX if len(boxes) == 1 else MULTI_BOX,
                "category": record["category"],
                # Official layout from TreeVGR inference_treebench.py.
                "question": _with_option_instruction(record["question"] + " Options:\n" + record["multi-choice options"]),
                "answer_format": "option",
                "answer": record["answer"],
                "option_texts": options,
                "gt_boxes": boxes,
                **_save_image(image_dir / f"{TREEBENCH}_{index}", base64.b64decode(record["image"])),
            }
        )
    return items


def smoke_ids(items: list[dict]) -> list[str]:
    """Largest image per benchmark plus the largest ZoomBench counting image (prereg §6 smoke)."""
    def largest(pool: list[dict]) -> str:
        return max(pool, key=lambda r: (r["image_size"][0] * r["image_size"][1], r["sample_id"]))["sample_id"]

    picks = [largest([r for r in items if r["benchmark"] == b]) for b in DATASETS]
    picks.append(largest([r for r in items if r["answer_format"] == "integer"]))
    return list(dict.fromkeys(picks))


def subset_ids(items: list[dict]) -> list[str]:
    """Seeded 25% random subset per benchmark for the subset conditions."""
    chosen = []
    for benchmark in DATASETS:
        ids = sorted(r["sample_id"] for r in items if r["benchmark"] == benchmark)
        chosen += random.Random(f"{SUBSET_SEED}:{benchmark}").sample(ids, round(SUBSET_FRACTION * len(ids)))
    return sorted(chosen)


# ── Geometry ─────────────────────────────────────────────────────────────────


def gt_box(row: dict) -> BBox:
    """Union of the ground-truth boxes, clipped to the image (ZoomBench boxes overrun by a few px)."""
    x1s, y1s, x2s, y2s = zip(*row["gt_boxes"])
    width, height = row["image_size"]
    return (
        max(0, math.floor(min(x1s))),
        max(0, math.floor(min(y1s))),
        min(width, math.ceil(max(x2s))),
        min(height, math.ceil(max(y2s))),
    )


def tile_boxes(size: tuple[int, int]) -> list[BBox]:
    """The 2x2 grid of the full image, row-major (H10)."""
    width, height = size
    return [
        (col * width // TILE_GRID, row * height // TILE_GRID, (col + 1) * width // TILE_GRID, (row + 1) * height // TILE_GRID)
        for row, col in itertools.product(range(TILE_GRID), repeat=2)
    ]


def zoomed_tiles(image: Image.Image) -> list[Image.Image]:
    """Every grid tile through the selected crop's pad/upscale pipeline (`crop_roi`)."""
    return [crop_roi(image, box) for box in tile_boxes(image.size)]


def fit(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    image = image.convert("RGB")
    return image if image.size == size else letterbox(image, size)


# ── Requests ─────────────────────────────────────────────────────────────────


def _data_url(path: str | Path, media_type: str) -> str:
    return f"data:{media_type};base64,{base64.b64encode(Path(path).read_bytes()).decode()}"


def _question_messages(row: dict, system_prompt: str) -> list[dict]:
    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": row["question"]},
                {
                    "type": "image_url",
                    "image_url": {"url": _data_url(row["image_path"], row["image_media_type"]), "detail": "auto"},
                },
            ],
        },
    ]


def _request(
    planner: PlannerSpec, messages: list[dict], *, tools: bool, sample: int | None = None
) -> dict:
    request: dict = {"model": planner.model, "messages": messages, planner.max_tokens_field: PLANNER_MAX_TOKENS}
    if planner.reasoning_effort is not None:
        request["reasoning_effort"] = planner.reasoning_effort
    if tools:
        request["tools"] = [ROI_TOOL_SCHEMA]
        request["parallel_tool_calls"] = False
    if sample is not None and planner.supports_temperature:
        request["temperature"] = SC_TEMPERATURE
        request["seed"] = SC_SEED + sample
    if planner.extra_body:
        request["extra_body"] = planner.extra_body
    return request


def localization_request(planner: PlannerSpec, row: dict) -> dict:
    return _request(planner, _question_messages(row, SINGLE_PASS_PROMPT), tools=True)


def replay_request(
    planner: PlannerSpec, row: dict, arguments: str, tool_text: str, images: Sequence[Path]
) -> dict:
    """The frozen pre-call history plus one condition's tool-call arguments, tool text and evidence."""
    messages = [
        *_question_messages(row, SINGLE_PASS_PROMPT),
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": TOOL_CALL_ID, "type": "function", "function": {"name": TOOL_NAME, "arguments": arguments}}
            ],
        },
        {"role": "tool", "tool_call_id": TOOL_CALL_ID, "content": [{"type": "text", "text": tool_text}]},
    ]
    if images:
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": _data_url(image, "image/png"), "detail": "auto"}}
                    for image in images
                ],
            }
        )
    return _request(planner, messages, tools=True)


def direct_request(planner: PlannerSpec, row: dict, sample: int | None = None) -> dict:
    return _request(planner, _question_messages(row, BASELINE_PROMPT), tools=False, sample=sample)


PATCH_PX = 32  # Luna's image patch: 12,500 x 5,000 px was reported as 391 x 157 = 61,387 patches


def fit_patches(url: str, max_patches: int | None) -> tuple[str, bool]:
    """The data URL, downscaled (aspect kept, PNG) only if it exceeds `max_patches`; and whether it was."""
    if max_patches is None:
        return url, False
    image = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
    width, height = image.size
    if math.ceil(width / PATCH_PX) * math.ceil(height / PATCH_PX) <= max_patches:
        return url, False
    scale = math.sqrt(max_patches / ((width / PATCH_PX) * (height / PATCH_PX)))
    while math.ceil(width * scale / PATCH_PX) * math.ceil(height * scale / PATCH_PX) > max_patches:
        scale *= 0.99
    resized = image.convert("RGB").resize((int(width * scale), int(height * scale)), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    resized.save(buffer, format="PNG")
    return f"data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode()}", True


def responses_request(request: dict, max_image_patches: int | None = None) -> dict:
    """Translate a canonical chat request to the Responses API (seed has no Responses field).

    Images over `max_image_patches` are downscaled; `resized_images` counts them and is not sent.
    """
    resized_images = 0

    def image_part(part: dict) -> dict:
        nonlocal resized_images
        url, resized = fit_patches(part["image_url"]["url"], max_image_patches)
        resized_images += resized
        return {"type": "input_image", "image_url": url, "detail": part["image_url"]["detail"]}

    items: list[dict] = []
    instructions = None
    for message in request["messages"]:
        role = message["role"]
        if role == "system":
            instructions = message["content"]
        elif role == "user":
            items.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": part["text"]} if part["type"] == "text" else image_part(part)
                        for part in message["content"]
                    ],
                }
            )
        elif role == "assistant":
            items += [
                {"type": "function_call", "call_id": c["id"], "name": c["function"]["name"], "arguments": c["function"]["arguments"]}
                for c in message["tool_calls"]
            ]
        else:
            text = " ".join(part["text"] for part in message["content"])
            items.append({"type": "function_call_output", "call_id": message["tool_call_id"], "output": text})
    out = {
        "model": request["model"],
        "instructions": instructions,
        "input": items,
        "max_output_tokens": request["max_output_tokens"],
        "store": False,
        "resized_images": resized_images,
    }
    if "reasoning_effort" in request:
        out["reasoning"] = {"effort": request["reasoning_effort"]}
    if "tools" in request:
        out["tools"] = [{"type": "function", **tool["function"]} for tool in request["tools"]]
        out["parallel_tool_calls"] = request["parallel_tool_calls"]
    if "temperature" in request:
        out["temperature"] = request["temperature"]
    if "extra_body" in request:
        out["extra_body"] = request["extra_body"]
    return out


def has_thought_marker(text: str | None) -> bool:
    return text is not None and any(m in text for m in (*THOUGHT_MARKERS, "<think>", "</think>"))


def _outcome(content: str | None, tool_calls: list | None, finish_reason: str | None, usage: dict) -> dict:
    return {
        "finish_reason": finish_reason,
        "returned_tool_call_count": len(tool_calls or []),
        "content_has_thought_marker": has_thought_marker(content),
        "usage": usage,
    }


def chat_completion_message(completion: dict) -> dict:
    choice = completion["choices"][0]
    message = choice["message"]
    usage = completion.get("usage") or {}
    return {
        "content": message.get("content"),
        "tool_calls": message.get("tool_calls"),
        "outcome": _outcome(
            message.get("content"),
            message.get("tool_calls"),
            choice.get("finish_reason"),
            {"input_tokens": usage.get("prompt_tokens", 0), "output_tokens": usage.get("completion_tokens", 0)},
        ),
    }


def responses_message(response: dict) -> dict:
    calls = [
        {"id": item["call_id"], "type": "function", "function": {"name": item["name"], "arguments": item["arguments"]}}
        for item in response["output"]
        if item["type"] == "function_call"
    ]
    texts = [
        part["text"]
        for item in response["output"]
        if item["type"] == "message"
        for part in item["content"]
        if part["type"] == "output_text"
    ]
    content = "".join(texts) if texts else None
    incomplete = (response.get("incomplete_details") or {}).get("reason")
    finish = "length" if incomplete == "max_output_tokens" else ("tool_calls" if calls else response.get("status"))
    usage = response.get("usage") or {}
    return {
        "content": content,
        "tool_calls": calls or None,
        "outcome": _outcome(
            content,
            calls,
            finish,
            {"input_tokens": usage.get("input_tokens", 0), "output_tokens": usage.get("output_tokens", 0)},
        ),
    }


def openai_chat(planner: PlannerSpec) -> Chat:
    from openai import OpenAI

    client = OpenAI(
        base_url=planner.base_url,
        api_key=os.environ[planner.api_key_env] if planner.api_key_env else "local",
        max_retries=0,
        timeout=AGENT_TIMEOUT_SECONDS,
    )

    def chat(request: dict, run_tag: str) -> dict:
        if planner.api == "responses":
            body = responses_request(request, planner.max_image_patches)
            resized_images = body.pop("resized_images")
            message = responses_message(client.responses.create(**body).model_dump())
            message["outcome"]["resized_images"] = resized_images
            return message
        body = dict(request)
        extra_body = body.pop("extra_body", None)
        completion = client.chat.completions.create(
            **body, extra_headers={RUN_TAG_HEADER: run_tag}, extra_body=extra_body
        )
        return chat_completion_message(completion.model_dump())

    return chat


def run_oas_end_to_end(planner: PlannerSpec) -> EndToEnd:
    """The natural single-pass crop-only `run_oas` loop (prereg §3 `end_to_end_single`)."""

    def run(row: dict, run_tag: str, detector: VLM, run_dir: Path) -> str:
        from ..agent import run_oas
        from ..config import OASConfig

        responses = planner.api == "responses"
        config = OASConfig(
            agent_model=planner.model,
            agent_base_url=None if responses else planner.base_url,
            agent_api_key=None
            if responses
            else (os.environ[planner.api_key_env] if planner.api_key_env else "local"),
            agent_max_tokens=PLANNER_MAX_TOKENS,
            request_tag=run_tag,
            single_pass=True,
            roi_output_mode="crop_only",
            max_roi_calls=1,
            max_turns=E2E_MAX_TURNS,
        )
        # Match the frozen requests: no reasoning setting when the planner config has none.
        config.reasoning = (
            {"effort": planner.reasoning_effort, "summary": "auto"} if planner.reasoning_effort else None  # type: ignore[assignment]
        )
        # run_oas sends the image itself; an image over the planner's patch limit goes as a fitted copy.
        image_path = row["image_path"]
        url, resized = (
            fit_patches(_data_url(image_path, row["image_media_type"]), planner.max_image_patches)
            if planner.max_image_patches
            else (None, False)
        )
        if url and resized:
            run_dir.mkdir(parents=True, exist_ok=True)
            image_path = str(run_dir / "fitted_image.png")
            Path(image_path).write_bytes(base64.b64decode(url.split(",", 1)[1]))
        return run_oas(image_path, row["question"], config, vlm=detector, run_dir=run_dir)

    return run


# ── Request checks ───────────────────────────────────────────────────────────


def _strip_none(value: object) -> object:
    if isinstance(value, dict):
        return {k: _strip_none(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_strip_none(v) for v in value]
    return value


def request_errors(request: dict, row: dict, evidence_shas: Sequence[str]) -> list[str]:
    """The base image is the manifest image and the evidence images are the locked replay images."""
    messages = sanitize_request_payload(request)["messages"]
    question = messages[1]["content"]
    errors = []
    if [p.get("text") for p in question if p["type"] == "text"] != [row["question"]]:
        errors.append("question text differs from manifest")
    if [_image_sha(p) for p in question if p["type"] == "image_url"] != [row["image_sha256"]]:
        errors.append("base image differs from manifest")
    if evidence_shas and [_image_sha(p) for p in messages[-1]["content"]] != list(evidence_shas):
        errors.append("evidence images differ from the locked replay images")
    return errors


def payload_mismatches(payload: dict, request: dict) -> list[str]:
    """Fields of the sent request that the server did not receive verbatim."""
    sent = {k: v for k, v in request.items() if k != "extra_body"} | request.get("extra_body", {})
    expected, received = _strip_none(sanitize_request_payload(sent)), _strip_none(payload)
    return [f"server received a different {key!r}" for key in expected if received.get(key) != expected[key]]


# ── Scoring ──────────────────────────────────────────────────────────────────

_INTEGER_RE = re.compile(r"^\s*(\d+)(?:[.)])?(?:\s|$)")


def parse_answer(text: str, row: dict) -> str | None:
    """Study 1's leading-answer rule: the row's option letters, or a leading integer for counting."""
    if has_thought_marker(text):
        return None
    if row["answer_format"] == "integer":
        match = _INTEGER_RE.match(text)
        return str(int(match.group(1))) if match else None
    letters = "".join(sorted(row["option_texts"]))
    match = re.match(rf"^\s*(?:\(([{letters}])\)|([{letters}])(?:[.)])?)(?:\s|$)", text, flags=re.IGNORECASE)
    return (match.group(1) or match.group(2)).upper() if match else None


def score(text: str, row: dict) -> dict:
    return scored(text, parse_answer(text, row), row)


def scored(text: str, parsed: str | None, row: dict) -> dict:
    return {
        "raw_prediction": text,
        "expected_label": row["answer"],
        "parsed_label": parsed,
        "parse_ok": parsed is not None,
        "correct": parsed == row["answer"],
    }


def majority_vote(labels: Sequence[str | None]) -> str | None:
    """Most frequent parsed answer; ties go to the earliest sample (prereg §3 `direct_sc3`)."""
    parsed = [label for label in labels if label is not None]
    if not parsed:
        return None
    counts = Counter(parsed)
    return next(label for label in parsed if counts[label] == max(counts.values()))


def label_leaks_gold(label: str, row: dict) -> bool:
    """The grounder label contains the gold option text or the gold number (H9 stratum)."""
    label = label.casefold()
    if row["answer_format"] == "integer":
        return re.search(rf"(?<!\d){row['answer']}(?!\d)", label) is not None
    gold = row["option_texts"][row["answer"]].casefold()
    return bool(gold) and gold in label


# ── Lock ─────────────────────────────────────────────────────────────────────


def run_name(planner: str, grounder: str, primary: str) -> str:
    """Run directory and order key: the planner under the primary grounder, else `planner@grounder`."""
    return planner if grounder == primary else f"{planner}@{grounder}"


def condition_orders(sample_ids: Sequence[str], name: str, conditions: Sequence[str]) -> dict[str, list[str]]:
    orders = {}
    for sample_id in sample_ids:
        order = list(conditions)
        random.Random(f"{ORDER_SEED}:{name}:{sample_id}").shuffle(order)
        orders[sample_id] = order
    return orders


def planned_caps(n_items: int, n_subset: int, n_smoke: int, planners: list[PlannerSpec], grounders: list[GrounderSpec]) -> dict:
    """Exact planned calls (prereg §6) plus CAP_SLACK, and each planner's dollar/GPU-hour cap."""
    extra_grounders = len(grounders) - 1
    planner_calls = (
        n_items * ITEM_CALLS
        + (n_subset + n_smoke) * SUBSET_ITEM_CALLS
        + n_smoke * ITEM_CALLS
        + extra_grounders * (n_items + n_smoke) * len(GROUNDED_CONDITIONS)
    )
    grounder_calls = n_items + n_subset + 2 * n_smoke + extra_grounders * (n_items + n_smoke)

    def slack(n: int) -> int:
        return math.ceil(n * (1 + CAP_SLACK))

    return {
        "planners": {
            p.name: {
                "planner_calls": slack(planner_calls),
                "grounder_calls": slack(grounder_calls),
                "usd": p.usd_cap,
                "gpu_hours": p.gpu_hours_cap,
            }
            for p in planners
        },
        "grounder_alone_calls": {g.name: slack(n_items + n_smoke) for g in grounders},
    }


def _image_inventory(rows: list[dict]) -> str:
    inventory = hashlib.sha256()
    for row in rows:
        inventory.update(f"{row['sample_id']}\0{sha256_file(Path(row['image_path']))}\n".encode())
    return inventory.hexdigest()


def write_lock(lock_dir: Path, items: list[dict], models: dict, revisions: dict[str, str]) -> str:
    """Persist manifest, plan and hashes; return the lock digest. No model access."""
    lock_dir = Path(lock_dir)
    if (lock_dir / "lock.json").exists():
        raise FileExistsError(f"lock already exists: {lock_dir}")
    planners, grounders = load_models(models)
    primary = grounders[0].name
    smoke, subset = set(smoke_ids(items)), set(subset_ids(items))
    manifest = [{**item, "smoke": item["sample_id"] in smoke, "subset": item["sample_id"] in subset} for item in items]
    sample_ids = [row["sample_id"] for row in manifest]
    plan = {
        "schema": "aidan_vision.paper_audit_plan.v2",
        "dataset_revisions": revisions,
        "item_counts": dict(Counter(row["benchmark"] for row in manifest)),
        "models": models,
        "answer_conditions": list(ANSWER_CONDITIONS),
        "grounded_conditions": list(GROUNDED_CONDITIONS),
        "subset_conditions": [SCAFFOLD_CROP, E2E],
        "smoke_ids": sorted(smoke),
        "subset_ids": sorted(subset),
        "condition_order": {
            run_name(p.name, g.name, primary): condition_orders(
                sample_ids,
                run_name(p.name, g.name, primary),
                ANSWER_CONDITIONS if g.name == primary else GROUNDED_CONDITIONS,
            )
            for p in planners
            for g in grounders
        },
        "seeds": {
            "subset": SUBSET_SEED,
            "shift": SHIFT_SEED,
            "order": ORDER_SEED,
            "self_consistency": SC_SEED,
        },
        "caps": planned_caps(len(manifest), len(subset), len(smoke), planners, grounders),
        "tile_grid": TILE_GRID,
        "planner_max_tokens": PLANNER_MAX_TOKENS,
        "grounder_answer_max_tokens": GROUNDER_ANSWER_MAX_TOKENS,
        "self_consistency": {"samples": SC_SAMPLES, "temperature": SC_TEMPERATURE},
        "max_shift_iou": MAX_SHIFT_IOU,
        "prompts_sha256": {
            "single_pass": hashlib.sha256(SINGLE_PASS_PROMPT.encode()).hexdigest(),
            "baseline": hashlib.sha256(BASELINE_PROMPT.encode()).hexdigest(),
        },
        "tool_schema": ROI_TOOL_SCHEMA,
        "tool_texts": {"image": TOOL_TEXT, "skipped": SKIPPED_TEXT},
    }
    atomic_write_json(lock_dir / "manifest.json", manifest)
    atomic_write_json(lock_dir / "plan.json", plan)
    atomic_write_json(
        lock_dir / "lock.json",
        {
            "manifest_sha256": sha256_file(lock_dir / "manifest.json"),
            "plan_sha256": sha256_file(lock_dir / "plan.json"),
            "image_inventory_sha256": _image_inventory(manifest),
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

    @property
    def planners(self) -> dict[str, PlannerSpec]:
        return {p.name: p for p in load_models(self.plan["models"])[0]}

    @property
    def grounders(self) -> dict[str, GrounderSpec]:
        """In registration order; the first is primary."""
        return {g.name: g for g in load_models(self.plan["models"])[1]}

    @property
    def primary_grounder(self) -> str:
        return next(iter(self.grounders))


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


class CapReached(RuntimeError):
    pass


class CountingVLM:
    def __init__(self, delegate: VLM) -> None:
        self.delegate = delegate
        self.call_count = 0

    def detect_roi(self, *args, **kwargs):
        self.call_count += 1
        return self.delegate.detect_roi(*args, **kwargs)


class PlannerRunner:
    """One planner under one grounder: localization, replay construction and answers in one phase root.

    Under the primary grounder the planner issues the localization call; under a further grounder
    the saved primary query is re-grounded and only GROUNDED_CONDITIONS are answered.
    """

    def __init__(
        self,
        lock: Lock,
        run_root: Path,
        phase: str,
        planner: PlannerSpec,
        grounder: str,
        chat: Chat,
        detector_factory: Callable[[], VLM],
        end_to_end: EndToEnd,
        clock: Callable[[], float] = time.perf_counter,
        vram_reader: Callable[[], list[dict]] | None = None,
    ) -> None:
        self.lock = lock
        self.run_root = Path(run_root).resolve()
        self.phase = phase
        self.planner = planner
        self.grounder = grounder
        self.primary = grounder == lock.primary_grounder
        self.name = run_name(planner.name, grounder, lock.primary_grounder)
        self.root = self.run_root / phase / self.name
        self.planner_root = self.run_root / phase / planner.name
        self.server_audit_root = self.run_root / "request_audit"
        self.client_audit = RequestAuditWriter(self.run_root / "client_audit")
        self.chat = chat
        self.detector_factory = detector_factory
        self.end_to_end = end_to_end
        self.clock = clock
        self.vram_reader = vram_reader
        self.caps = lock.plan["caps"]["planners"][planner.name]
        self.totals = planner_totals(self.run_root, planner.name)
        self._ids = itertools.count(time.time_ns())
        self._detector: VLM | None = None

    def detector(self) -> VLM:
        if self._detector is None:
            self._detector = self.detector_factory()
        return self._detector

    def release_detector(self) -> None:
        release = getattr(self._detector, "release", None)
        if release is not None:
            release()
        self._detector = None

    def tag(self, row: dict, step: str) -> str:
        return f"paper:{self.phase}:{self.name}:{row['sample_id']}::{step}"

    def _check_caps(self, planner_calls: int, grounder_calls: int = 0) -> None:
        t, caps = self.totals, self.caps
        if (
            t["planner_calls"] + planner_calls > caps["planner_calls"]
            or t["grounder_calls"] + grounder_calls > caps["grounder_calls"]
            or (caps["usd"] is not None and t["usd"] + self.planner.reserve_usd(planner_calls) > caps["usd"])
            or (caps["gpu_hours"] is not None and t["planner_seconds"] / 3600 >= caps["gpu_hours"])
        ):
            raise CapReached(f"{self.planner.name}: cap reached at {t} (caps {caps})")

    def _write(self, path: Path, record: dict) -> dict:
        for key in self.totals:
            self.totals[key] += record[key]
        atomic_write_json(path, record)
        return record

    def _record(self, row: dict, step: str) -> dict:
        return {
            "sample_id": row["sample_id"],
            "benchmark": row["benchmark"],
            "stratum": row["stratum"],
            "answer_format": row["answer_format"],
            "planner": self.planner.name,
            "grounder": self.grounder,
            "condition": step,
            "run_tag": self.tag(row, step),
            "planner_calls": 0,
            "grounder_calls": 0,
            "usd": 0.0,
            "planner_seconds": 0.0,
            "outcomes": [],
        }

    def _call(self, request: dict, run_tag: str, record: dict) -> dict:
        """One audited planner call; calls, cost and time accrue to `record` even on failure."""
        request_id = next(self._ids)
        self.client_audit.write(request_id, run_tag, request)
        record["planner_calls"] += 1
        started = self.clock()
        try:
            message = self.chat(request, run_tag)
        finally:
            record["planner_seconds"] += self.clock() - started
        self.client_audit.write_response(request_id, run_tag, message["outcome"])
        outcome = dict(message["outcome"])
        record["usd"] += self.planner.cost_usd(outcome.get("usage"))
        if self.planner.server_audit:
            requests = load_audit_records(self.server_audit_root, run_tag)
            responses = load_response_records(self.server_audit_root, run_tag)
            if len(requests) != 1 or len(responses) != 1:
                raise RuntimeError(f"{run_tag}: expected one server audit, found {len(requests)}/{len(responses)}")
            mismatches = payload_mismatches(requests[0]["payload"], request)
            if mismatches:
                raise RuntimeError("; ".join(mismatches))
            outcome["server"] = responses[0]["outcome"]
        record["outcomes"].append(outcome)
        return message

    # Localization: one policy turn (primary grounder only) and one grounder call per row.

    def localize(self, row: dict) -> dict:
        path = self.root / "localization" / f"{_key(row['sample_id'])}.json"
        if path.exists():
            return _read(path)
        self._check_caps(int(self.primary), 1)
        record = {**self._record(row, "localize"), "state": "error"}
        try:
            if self.primary:
                message = self._call(localization_request(self.planner, row), record["run_tag"], record)
                calls = message.get("tool_calls") or []
                if len(calls) != 1 or calls[0]["function"]["name"] != TOOL_NAME:
                    raise RuntimeError(f"policy issued {len(calls)} registered tool calls")
                arguments = calls[0]["function"]["arguments"]
                query = json.loads(arguments).get("prompt")
                if not isinstance(query, str) or not query.strip():
                    raise RuntimeError("policy tool call has no localization prompt")
            else:
                planner_localization = _read(self.planner_root / "localization" / path.name)
                if "localization_query" not in planner_localization:
                    raise RuntimeError("the planner issued no localization query")
                query, arguments = planner_localization["localization_query"], planner_localization["tool_arguments"]
            # Kept even if grounding fails, so further grounders can answer the same query.
            record.update(localization_query=query, tool_arguments=arguments, grounder_calls=1)
            result = self.detector().detect_roi(row["image_path"], query, None)
            crop_path = self.root / "replay" / _key(row["sample_id"]) / "detector_crop.png"
            crop_path.parent.mkdir(parents=True, exist_ok=True)
            result.crop.convert("RGB").save(crop_path, format="PNG")
            record.update(
                state="success",
                detector_label=result.label,
                bbox=list(result.bbox),
                crop_size=list(result.crop.size),
            )
        except CapReached:
            raise
        except Exception as error:
            record.update(error_type=type(error).__name__, error_message=str(error), traceback=traceback.format_exc())
        return self._write(path, record)

    def run_end_to_end(self, row: dict) -> dict:
        path = self.root / "results" / _key(row["sample_id"]) / f"{E2E}.json"
        if path.exists():
            return _read(path)
        self._check_caps(E2E_MAX_TURNS, 1)
        record = self._record(row, E2E)
        detector = CountingVLM(self.detector())
        started = self.clock()
        try:
            content = self.end_to_end(row, record["run_tag"], detector, path.parent / "e2e_run")
            record.update(score(content or "", row))
        except Exception as error:
            record.update(
                failure="answer_error",
                error_type=type(error).__name__,
                error_message=str(error),
                traceback=traceback.format_exc(),
                **score("", row),
            )
        record["planner_seconds"] = self.clock() - started
        record["grounder_calls"] = detector.call_count
        if self.planner.server_audit:
            record["planner_calls"] = len(load_audit_records(self.server_audit_root, record["run_tag"]))
        else:
            # run_oas exposes no usage, so the turn bound and its dollar reserve are charged.
            record["planner_calls"] = E2E_MAX_TURNS
            record["usd"] = self.planner.reserve_usd(E2E_MAX_TURNS)
            record["usd_is_upper_bound"] = True
        return self._write(path, record)

    def lock_replays(self, rows: list[dict]) -> None:
        """Build and hash every replay image before any answer call (shift fallback needs all rows).

        Each image condition stores a list of images; only `zoomed_tiles` has more than one.
        """
        localizations = {r["sample_id"]: self.localize(r) for r in rows}
        crops = {
            s: self.root / "replay" / _key(s) / "detector_crop.png"
            for s, loc in localizations.items()
            if loc["state"] == "success"
        }
        for index, row in enumerate(rows):
            sample_id = row["sample_id"]
            path = self.root / "replay" / _key(sample_id) / "replay.json"
            if path.exists() or sample_id not in crops:
                continue
            base = Image.open(row["image_path"]).convert("RGB")
            selected = Image.open(crops[sample_id]).convert("RGB")
            bbox = tuple(localizations[sample_id]["bbox"])
            shift = shifted_bbox(base.size, bbox, random.Random(f"{SHIFT_SEED}:{sample_id}"))
            record = {"sample_id": sample_id, "shift_bbox": list(shift) if shift else None, "shift_fallback_from": None}
            if shift is not None:
                record["shift_iou"] = iou(shift, bbox)
                shifted = crop_roi(base, shift)
            else:
                donor = _fallback_donor(rows, index, crops)
                record["shift_fallback_from"] = donor
                shifted = Image.open(crops[donor]) if donor else None
            record["shift_letterboxed"] = shifted is not None and shifted.size != selected.size
            images = {SELECTED: [selected], SHIFTED: [fit(shifted, selected.size)] if shifted is not None else None}
            if self.primary:
                oracle_box = gt_box(row)
                oracle = crop_roi(base, oracle_box)
                record.update(oracle_box=list(oracle_box), oracle_letterboxed=oracle.size != selected.size)
                images |= {
                    FULL: [letterbox(base, selected.size)],
                    BLACK: [Image.new("RGB", selected.size, (0, 0, 0))],
                    TILES: zoomed_tiles(base),
                    ORACLE: [fit(oracle, selected.size)],
                }
            record["images"] = {}
            for condition, condition_images in images.items():
                if condition_images is None:
                    continue
                record["images"][condition] = []
                for number, image in enumerate(condition_images):
                    image_path = path.parent / (f"{condition}.png" if len(condition_images) == 1 else f"{condition}_{number}.png")
                    image.save(image_path, format="PNG")
                    record["images"][condition].append(
                        {"path": image_path.name, "sha256": sha256_file(image_path), "size": list(image.size)}
                    )
            atomic_write_json(path, record)

    def evidence(self, row: dict, condition: str) -> tuple[str, str, list[Path], list[str]] | None:
        """(tool-call arguments, tool text, evidence images, their locked shas), or None if unavailable."""
        directory = self.root / "replay" / _key(row["sample_id"])
        localization = _read(self.root / "localization" / f"{_key(row['sample_id'])}.json")
        replay = _read(directory / "replay.json") if (directory / "replay.json").exists() else None
        if localization["state"] != "success" or replay is None:
            return None
        if condition in IMAGE_CONDITIONS or condition == SCAFFOLD_CROP:
            images = replay["images"].get(SELECTED if condition == SCAFFOLD_CROP else condition)
            if images is None:
                return None
            arguments = localization["tool_arguments"] if condition == SCAFFOLD_CROP else "{}"
            return arguments, TOOL_TEXT, [directory / i["path"] for i in images], [i["sha256"] for i in images]
        if condition == SCAFFOLD:
            return localization["tool_arguments"], SKIPPED_TEXT, [], []
        payload = build_roi_tool_payload(
            prompt="",
            source="base",
            bbox=tuple(localization["bbox"]),
            label=localization["detector_label"],
            mode="label_only" if condition == LABEL else "bbox_only",
        )
        return "{}", payload.text, [], []

    # Answers: one continuation per (row, condition); self-consistency takes three samples.

    def answer(self, row: dict, condition: str) -> dict:
        path = self.root / "results" / _key(row["sample_id"]) / f"{condition}.json"
        if path.exists():
            return _read(path)
        record = self._record(row, condition)
        if condition == SC3:
            return self._answer_self_consistency(row, path, record)
        evidence_shas: list[str] = []
        if condition == DIRECT:
            request = direct_request(self.planner, row)
        else:
            evidence = self.evidence(row, condition)
            if evidence is None:
                # Intention-to-treat: a failed localization or replay construction scores incorrect.
                return self._write(path, {**record, "failure": "replay_unavailable", **score("", row)})
            arguments, tool_text, images, evidence_shas = evidence
            request = replay_request(self.planner, row, arguments, tool_text, images)
        self._check_caps(1)
        try:
            errors = request_errors(request, row, evidence_shas)
            if errors:
                raise RuntimeError("; ".join(errors))
            message = self._call(request, record["run_tag"], record)
            record["emitted_tool_call"] = bool(message.get("tool_calls"))
            record.update(score("" if record["emitted_tool_call"] else (message.get("content") or ""), row))
        except CapReached:
            raise
        except Exception as error:
            record.update(
                failure="answer_error",
                error_type=type(error).__name__,
                error_message=str(error),
                traceback=traceback.format_exc(),
                **score("", row),
            )
        return self._write(path, record)

    def _answer_self_consistency(self, row: dict, path: Path, record: dict) -> dict:
        self._check_caps(SC_SAMPLES)
        samples = []
        for sample in range(SC_SAMPLES):
            try:
                request = direct_request(self.planner, row, sample)
                errors = request_errors(request, row, [])
                if errors:
                    raise RuntimeError("; ".join(errors))
                message = self._call(request, f"{record['run_tag']}:{sample}", record)
                content = "" if message.get("tool_calls") else (message.get("content") or "")
                samples.append({"raw_prediction": content, "parsed_label": parse_answer(content, row)})
            except Exception as error:
                samples.append({"error_type": type(error).__name__, "error_message": str(error), "parsed_label": None})
        voted = majority_vote([s["parsed_label"] for s in samples])
        record.update(samples=samples, **scored(json.dumps([s.get("raw_prediction") for s in samples]), voted, row))
        if all("error_type" in s for s in samples):
            record.update(failure="answer_error", error_message=samples[0]["error_message"])
        return self._write(path, record)

    def execute(self, rows: list[dict]) -> None:
        if not self.primary:
            missing = [r["sample_id"] for r in rows if not (self.planner_root / "localization" / f"{_key(r['sample_id'])}.json").exists()]
            if missing:
                raise RuntimeError(f"{self.name}: run the primary grounder first; {len(missing)} localizations missing")
        consecutive = 0
        for row in rows:
            failed = self.localize(row)["state"] == "error"
            if self.primary and (row["subset"] or self.phase == SMOKE):
                self.run_end_to_end(row)
            consecutive = consecutive + 1 if failed else 0
            if consecutive >= MAX_CONSECUTIVE_ERRORS:
                raise RuntimeError(f"stopped after {consecutive} consecutive localization errors")
        if self.phase == SMOKE and self.vram_reader is not None:
            # Planner server and grounder are both resident here, the peak the gate checks.
            atomic_write_json(self.root / "vram.json", {"gpus": self.vram_reader()})
        self.release_detector()
        self.lock_replays(rows)
        consecutive = 0
        for row in rows:
            for condition in self.lock.plan["condition_order"][self.name][row["sample_id"]]:
                if condition == SCAFFOLD_CROP and not (row["subset"] or self.phase == SMOKE):
                    continue
                failed = self.answer(row, condition).get("failure") == "answer_error"
                consecutive = consecutive + 1 if failed else 0
                if consecutive >= MAX_CONSECUTIVE_ERRORS:
                    raise RuntimeError(f"stopped after {consecutive} consecutive answer errors")


def _fallback_donor(rows: list[dict], index: int, crops: dict[str, Path]) -> str | None:
    """Next row of the same benchmark and stratum, in fixed cyclic order, that has a selected crop."""
    target = rows[index]
    cycle = [r["sample_id"] for r in rows if (r["benchmark"], r["stratum"]) == (target["benchmark"], target["stratum"])]
    start = cycle.index(target["sample_id"])
    for offset in range(1, len(cycle)):
        donor = cycle[(start + offset) % len(cycle)]
        if donor in crops:
            return donor
    return None


TOTAL_KEYS = ("planner_calls", "grounder_calls", "usd", "planner_seconds")


def _records(directory: Path) -> list[dict]:
    paths = [*directory.glob("localization/*.json"), *directory.glob("results/*/*.json")]
    return [_read(path) for path in paths]


def planner_totals(run_root: Path, planner: str) -> dict:
    """Calls, dollars and seconds already spent by one planner, under every grounder, in both phases."""
    directories = [
        directory
        for phase in (SMOKE, MAIN)
        for directory in (Path(run_root) / phase / planner, *(Path(run_root) / phase).glob(f"{planner}@*"))
    ]
    records = [r for directory in directories for r in _records(directory)]
    return {key: sum(r[key] for r in records) for key in TOTAL_KEYS}


def run_grounder_alone(
    lock: Lock, run_root: Path, phase: str, rows: list[dict], grounder: str, detector_factory: Callable[[], VLM]
) -> None:
    """One grounder answering each item directly (prereg §3 `grounder_alone`)."""
    root = Path(run_root) / phase / GROUNDER / grounder
    spent = sum(1 for p in (SMOKE, MAIN) for _ in (Path(run_root) / p / GROUNDER / grounder).glob("*.json"))
    detector = None
    for row in rows:
        path = root / f"{_key(row['sample_id'])}.json"
        if path.exists():
            continue
        if spent + 1 > lock.plan["caps"]["grounder_alone_calls"][grounder]:
            raise CapReached(f"{grounder} grounder_alone cap reached at {spent}")
        detector = detector or detector_factory()
        record = {
            "sample_id": row["sample_id"],
            "benchmark": row["benchmark"],
            "stratum": row["stratum"],
            "answer_format": row["answer_format"],
            "planner": None,
            "grounder": grounder,
            "condition": GROUNDER,
            "grounder_calls": 1,
        }
        started = time.perf_counter()
        try:
            content = detector.answer(row["image_path"], row["question"], BASELINE_PROMPT, GROUNDER_ANSWER_MAX_TOKENS)
            record.update(score(content, row))
        except Exception as error:
            record.update(
                failure="answer_error",
                error_type=type(error).__name__,
                error_message=str(error),
                traceback=traceback.format_exc(),
                **score("", row),
            )
        record["seconds"] = time.perf_counter() - started
        atomic_write_json(path, record)
        spent += 1
    release = getattr(detector, "release", None)
    if release is not None:
        release()


# ── Gates and CLI ────────────────────────────────────────────────────────────


def implementation_hashes() -> dict[str, str]:
    package = Path(__file__).resolve().parents[1]
    files = [
        "benchmarks/paper_audit.py",
        "benchmarks/paper_audit_analysis.py",
        "benchmarks/frozen_replay.py",
        "benchmarks/frozen_replay_analysis.py",
        "benchmarks/probe_analysis.py",
        "agent.py",
        "config.py",
        "request_audit.py",
        "roi.py",
        "roi_tool_output.py",
        "server_protocol.py",
        "vlm/__init__.py",
        "vlm/local.py",
        "vlm/openai_compatible.py",
    ]
    hashes = {name: sha256_file(package / name) for name in files}
    for server in ("gemma_server.py", "qwen_server.py"):
        hashes[server] = sha256_file(package.parent / server)
    return hashes


def gpu_memory() -> list[dict]:
    """Used and total MiB per GPU from nvidia-smi."""
    output = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [
        dict(zip(("index", "used_mib", "total_mib"), map(int, line.split(","))))
        for line in output.strip().splitlines()
    ]


def check_smoke_gate(lock: Lock, run_root: Path, rows: list[dict]) -> dict:
    """Operational checks on the smoke rows; prediction correctness is not a criterion."""
    run_root = Path(run_root)
    errors: list[str] = []
    vram: dict[str, list[dict]] = {}
    extra_grounders = len(lock.grounders) - 1
    for (name, planner), grounder in itertools.product(lock.planners.items(), lock.grounders):
        primary = grounder == lock.primary_grounder
        run = run_name(name, grounder, lock.primary_grounder)
        root = run_root / SMOKE / run
        if not (root / "vram.json").exists():
            errors.append(f"{run}: no smoke run")
            continue
        vram[run] = _read(root / "vram.json")["gpus"]
        for gpu in vram[run]:
            if gpu["total_mib"] - gpu["used_mib"] < MIN_VRAM_HEADROOM_MIB:
                errors.append(f"{run}: GPU {gpu['index']} VRAM headroom below {MIN_VRAM_HEADROOM_MIB} MiB")
        for row in rows:
            sid, key = row["sample_id"], _key(row["sample_id"])
            localization = _read(root / "localization" / f"{key}.json")
            if localization["state"] != "success" or (localization["planner_calls"], localization["grounder_calls"]) != (int(primary), 1):
                errors.append(f"{run}/{sid}: localization did not succeed with the planned planner and grounder calls")
                continue
            replay = _read(root / "replay" / key / "replay.json")
            images = replay["images"]
            expected = set(IMAGE_CONDITIONS) if primary else {SELECTED, SHIFTED}
            single = [tuple(i["size"]) for c, listed in images.items() if c != TILES for i in listed]
            if set(images) != expected or len(set(single)) != 1 or len(images.get(TILES, [None] * 4)) != TILE_GRID**2:
                errors.append(f"{run}/{sid}: replay images missing, or single-image dimensions differ")
            if replay["shift_bbox"] is not None and replay["shift_iou"] > MAX_SHIFT_IOU:
                errors.append(f"{run}/{sid}: shifted crop IoU {replay['shift_iou']} exceeds bound")
            if primary and Image.open(root / "replay" / key / f"{BLACK}.png").getextrema() != ((0, 0),) * 3:
                errors.append(f"{run}/{sid}: black crop is not black")
            for condition in (*ANSWER_CONDITIONS, E2E) if primary else GROUNDED_CONDITIONS:
                result = _read(root / "results" / key / f"{condition}.json")
                if result.get("failure"):
                    errors.append(f"{run}/{sid}/{condition}: {result['failure']}: {result.get('error_message', '')}")
                for outcome in result["outcomes"]:
                    if outcome["content_has_thought_marker"]:
                        errors.append(f"{run}/{sid}/{condition}: thought-channel leakage in content")
                    server = outcome.get("server")
                    if planner.server_audit and (server is None or server.get("max_seq_len") != planner.server_max_seq_len):
                        errors.append(f"{run}/{sid}/{condition}: server max_seq_len is not {planner.server_max_seq_len}")
                    if planner.server_audit and condition == SC3 and (server or {}).get("sampler") != "categorical":
                        errors.append(f"{run}/{sid}/{condition}: self-consistency was not sampled")
    for name in lock.planners:
        totals = planner_totals(run_root, name)
        expected_calls = (
            len(rows) * (ITEM_CALLS + SUBSET_ITEM_CALLS + extra_grounders * len(GROUNDED_CONDITIONS)),
            len(rows) * (2 + extra_grounders),
        )
        if (totals["planner_calls"], totals["grounder_calls"]) != expected_calls:
            errors.append(f"{name}: smoke calls planner={totals['planner_calls']}, grounder={totals['grounder_calls']}, expected {expected_calls}")
    for grounder, row in itertools.product(lock.grounders, rows):
        path = run_root / SMOKE / GROUNDER / grounder / f"{_key(row['sample_id'])}.json"
        if not path.exists() or _read(path).get("failure"):
            errors.append(f"grounder_alone/{grounder}/{row['sample_id']}: {_read(path).get('error_message', '') if path.exists() else 'missing'}")
    return {
        "schema": "aidan_vision.paper_audit_smoke_gate.v2",
        "sample_ids": [row["sample_id"] for row in rows],
        "passed": not errors,
        "errors": errors,
        "vram": vram,
        "prediction_correctness_required": False,
        "implementation_hashes": implementation_hashes(),
    }


def collect_results(lock: Lock, run_root: Path) -> list[dict] | None:
    """Every main-phase result row, with H9/H11 item covariates, once all are terminal; else None.

    A further grounder's cell takes its GROUNDED_CONDITIONS from its own run and the
    grounder-independent core conditions from the planner's primary run; covariates come from the
    cell's own localization.
    """
    main = Path(run_root) / MAIN
    rows: list[dict] = []
    for name, grounder in itertools.product(lock.planners, lock.grounders):
        primary = grounder == lock.primary_grounder
        run = run_name(name, grounder, lock.primary_grounder)
        for item in lock.manifest:
            key = _key(item["sample_id"])
            localization_path = main / run / "localization" / f"{key}.json"
            if primary:
                conditions = (*ANSWER_CONDITIONS, E2E) if item["subset"] else CORE_CONDITIONS
                paths = [main / run / "results" / key / f"{c}.json" for c in conditions]
            else:
                paths = [
                    main / (run if c in GROUNDED_CONDITIONS else name) / "results" / key / f"{c}.json"
                    for c in CORE_CONDITIONS
                ]
            if not localization_path.exists() or not all(p.exists() for p in paths):
                return None
            localization = _read(localization_path)
            success = localization["state"] == "success"
            covariates = {
                "grounder": grounder,
                "label_leaks_gold": success and label_leaks_gold(localization["detector_label"], item),
                "selected_gt_iou": iou(tuple(localization["bbox"]), gt_box(item)) if success else None,
            }
            rows += [{**_read(p), **covariates} for p in paths]
    grounder_paths = [
        main / GROUNDER / grounder / f"{_key(item['sample_id'])}.json" for grounder in lock.grounders for item in lock.manifest
    ]
    if not all(p.exists() for p in grounder_paths):
        return None
    return rows + [_read(p) for p in grounder_paths]


def _provenance(argv: Sequence[str]) -> dict:
    import importlib.metadata

    try:
        smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as error:
        smi = f"unavailable: {error}"
    packages = {}
    for name in ("openai", "openai-agents", "torch", "transformers", "qwen-vl-utils", "Pillow", "datasets"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "created_at": datetime.now(UTC).isoformat(),
        "argv": list(argv),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": packages,
        "nvidia_smi": smi,
    }


def _resolve_revision(spec: DatasetSpec) -> str:
    from huggingface_hub import HfApi

    for commit in HfApi().list_repo_commits(spec.repository, repo_type="dataset"):
        if commit.commit_id.startswith(spec.revision_prefix):
            return commit.commit_id
    raise ValueError(f"{spec.repository}: no commit with prefix {spec.revision_prefix}")


def _lock_command(args: argparse.Namespace) -> int:
    from datasets import Image as ImageFeature
    from datasets import load_dataset

    models = json.loads(Path(args.models).read_text())
    load_models(models)
    lock_dir = Path(args.output_dir).resolve()
    revisions = {benchmark: _resolve_revision(spec) for benchmark, spec in DATASETS.items()}
    zoom = load_dataset(DATASETS[ZOOMBENCH].repository, split=DATASETS[ZOOMBENCH].split, revision=revisions[ZOOMBENCH])
    zoom = zoom.remove_columns("crop_image").cast_column("image", ImageFeature(decode=False))
    tree = load_dataset(DATASETS[TREEBENCH].repository, split=DATASETS[TREEBENCH].split, revision=revisions[TREEBENCH])
    items = zoombench_items(zoom, lock_dir / "images") + treebench_items(tree, lock_dir / "images")
    counts = Counter(item["benchmark"] for item in items)
    if counts != {b: spec.expected_items for b, spec in DATASETS.items()}:
        raise ValueError(f"item counts {dict(counts)} differ from the registration")
    digest = write_lock(lock_dir, items, models, revisions)
    print(f"Paper-audit lock: {len(items)} items -> {lock_dir}\nlock digest: {digest}")
    return 0


def _run_command(
    args: argparse.Namespace,
    chats: dict[str, Chat] | None,
    detector_factories: dict[str, Callable[[], VLM]] | None,
    end_to_end: dict[str, EndToEnd] | None,
    vram_reader: Callable[[], list[dict]],
) -> int:
    lock = load_lock(args.lock_dir, args.lock_digest)
    run_root = Path(args.output_dir).resolve()
    hashes = implementation_hashes()
    grounders = [args.grounder] if args.grounder else list(lock.grounders)
    stage = "_".join(
        [SMOKE if args.smoke else MAIN, f"planner_{args.planner}" if args.planner else "grounder_alone", *grounders]
    )
    run_root.mkdir(parents=True, exist_ok=True)
    started = datetime.now(UTC)
    atomic_write_json(
        run_root / "run_headers" / f"{stage}_{started.strftime('%Y%m%dT%H%M%SZ')}.json",
        {
            "schema": "aidan_vision.paper_audit_header.v1",
            "created_at": started.isoformat(),
            "lock_dir": str(lock.lock_dir),
            "lock_digest": lock.digest,
            "stage": stage,
            "benchmark": args.benchmark,
            "dry_run": args.dry_run,
            "implementation_hashes": hashes,
            "provenance": _provenance(sys.argv[1:]),
        },
    )
    if args.dry_run:
        print(f"Dry run validated lock {lock.digest} ({len(lock.manifest)} items); no model calls started.")
        return 0
    if not args.smoke:
        smoke_path = run_root / "smoke_gate.json"
        gate = _read(smoke_path) if smoke_path.exists() else {}
        if gate.get("passed") is not True or gate.get("implementation_hashes") != hashes:
            raise SystemExit(f"full execution requires a passing smoke gate for this implementation at {smoke_path}")

    phase = SMOKE if args.smoke else MAIN
    rows = [r for r in lock.manifest if (r["smoke"] if args.smoke else True)]
    if args.benchmark:
        rows = [r for r in rows if r["benchmark"] == args.benchmark]
    factories = detector_factories or {name: grounder_factory(spec) for name, spec in lock.grounders.items()}
    for grounder in grounders:
        if args.grounder_alone:
            run_grounder_alone(lock, run_root, phase, rows, grounder, factories[grounder])
            continue
        planner = lock.planners[args.planner]
        PlannerRunner(
            lock,
            run_root,
            phase,
            planner,
            grounder,
            (chats or {}).get(planner.name) or openai_chat(planner),
            factories[grounder],
            (end_to_end or {}).get(planner.name) or run_oas_end_to_end(planner),
            vram_reader=vram_reader,
        ).execute(rows)
    return 0


def _gate_command(args: argparse.Namespace) -> int:
    lock = load_lock(args.lock_dir, args.lock_digest)
    gate = check_smoke_gate(lock, args.output_dir, [r for r in lock.manifest if r["smoke"]])
    atomic_write_json(Path(args.output_dir) / "smoke_gate.json", gate)
    print(json.dumps({"smoke_passed": gate["passed"], "errors": gate["errors"]}, indent=2))
    return 0 if gate["passed"] else 1


def _analyze_command(args: argparse.Namespace) -> int:
    lock = load_lock(args.lock_dir, args.lock_digest)
    results = collect_results(lock, args.output_dir)
    if results is None:
        print("Not every main-phase attempt is terminal; no analysis written.")
        return 1
    contrast = lock.plan["models"].get("visual_budget_contrast")
    analysis = analyze_paper_audit(results, tuple(contrast) if contrast else None)
    atomic_write_json(Path(args.output_dir) / "analysis.json", analysis)
    print(f"{len(results)} attempts terminal; analysis written to {Path(args.output_dir) / 'analysis.json'}")
    return 0


def main(
    argv: Sequence[str] | None = None,
    *,
    chats: dict[str, Chat] | None = None,
    detector_factories: dict[str, Callable[[], VLM]] | None = None,
    end_to_end: dict[str, EndToEnd] | None = None,
    vram_reader: Callable[[], list[dict]] = gpu_memory,
) -> int:
    parser = argparse.ArgumentParser(description="Study 2 paper audit on ZoomBench and TreeBench")
    commands = parser.add_subparsers(dest="command", required=True)
    lock_parser = commands.add_parser("lock", help="download data and build the dry lock; no model access")
    lock_parser.add_argument("--models", required=True, type=Path)
    lock_parser.add_argument("--output-dir", required=True, type=Path)
    for name in ("run", "gate", "analyze"):
        sub = commands.add_parser(name)
        sub.add_argument("--lock-dir", required=True, type=Path)
        sub.add_argument("--lock-digest", required=True)
        sub.add_argument("--output-dir", required=True, type=Path)
        if name == "run":
            mode = sub.add_mutually_exclusive_group(required=True)
            mode.add_argument("--planner")
            mode.add_argument("--grounder-alone", action="store_true")
            sub.add_argument("--grounder", help="one grounder (default: every grounder, primary first)")
            sub.add_argument("--smoke", action="store_true", help="the smoke rows, under smoke/")
            sub.add_argument("--dry-run", action="store_true")
            sub.add_argument("--benchmark", choices=sorted(DATASETS))
    args = parser.parse_args(argv)
    if args.command == "lock":
        return _lock_command(args)
    if args.command == "gate":
        return _gate_command(args)
    if args.command == "analyze":
        return _analyze_command(args)
    return _run_command(args, chats, detector_factories, end_to_end, vram_reader)


if __name__ == "__main__":
    raise SystemExit(main())
