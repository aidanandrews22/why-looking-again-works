"""Study 3 Part B: white-box mechanism study on Qwen2.5-VL-7B (ZoomBench MC, two budgets).

Implements pre-registration-mechanism.md §5 with the amendments in pre-registration-mechanism-partB.md
(B1-B10). One forward pass per condition or intervention; the answer is the argmax over the option
letters' next-token logits. Interventions act inside the language model's attention (an additive mask
built per pass) or on the image embeddings (encoder patching).

Stages: `lock` (CPU) -> `run --phase smoke` -> `gate` -> `run --phase calibration --budget B`
-> `select --budget B` -> `run --phase evaluation --budget B` -> `analyze`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator, Sequence

from PIL import Image, ImageDraw

from ..roi import BBox, crop_roi, get_padded_roi_bbox
from .frozen_replay import shifted_bbox
from .frozen_replay_analysis import _contrast, _matched
from .mechanism_audit import BOXED, CROP_LOWRES, GRAY, MASKED, RED, _stroke
from .paper_audit import _key, _provenance, _read, gpu_memory, gt_box, load_lock as load_study2_lock
from .paper_audit_analysis import FULL, ORACLE, ZOOMBENCH
from .probe_analysis import _percentile
from .probe_run import atomic_write_json, sha256_file

MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
BUDGETS = {"low": 280 * 48**2, "high": 2048**2}
MIN_PIXELS = 3136
PATCH = 28  # one merged visual token covers 28 x 28 encoded pixels
CALIBRATION_SEED = 20261110
CALIBRATION_FRACTION = 0.2
SHIFT_SEED = 20261111
BOOTSTRAP_SEED = 20261117
RESAMPLES = 10_000
N_SINKS = 8
BETAS = (0.5, 1.0, 2.0, 4.0)
WINDOW_NAMES = ("middle", "last", "all")
SMOKE_ITEMS = 10
SMOKE_STEER = ("middle", 1.0)
PATCH_TOLERANCE = 1e-2
MIN_HEADROOM_MIB = 1024
EVIDENCE_QUANTILE = 0.95
GPU_INDEX = 1  # the RTX 4090, research-a2's queue
CONDITIONS = (FULL, ORACLE, CROP_LOWRES, MASKED, BOXED)
MASKED_SHIFTED = "masked_shifted"
SMOKE, CALIBRATION, EVALUATION = "smoke", "calibration", "evaluation"
SUPPORT, MATCH = 0.05, 0.03


def windows(n_layers: int) -> dict[str, list[int]]:
    """B5's layer windows: middle third, last third, all."""
    third = n_layers // 3
    return {"middle": list(range(third, 2 * third)), "last": list(range(2 * third, n_layers)), "all": list(range(n_layers))}


def steer_grid() -> list[tuple[str, float]]:
    return [(window, beta) for window in WINDOW_NAMES for beta in BETAS]


# ── Items, geometry and images ───────────────────────────────────────────────


def encoded_size(size: Sequence[int], budget: int) -> tuple[int, int]:
    """(width, height) the processor encodes an image of `size` at, per Qwen's smart_resize."""
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

    height, width = smart_resize(size[1], size[0], factor=PATCH, min_pixels=MIN_PIXELS, max_pixels=budget)
    return width, height


def _scale(size: Sequence[int], budget: int) -> float:
    width, height = encoded_size(size, budget)
    return math.sqrt(width * height / (size[0] * size[1]))


def item_geometry(row: dict) -> dict:
    """Padded box, the oracle crop's side, f at the low budget (B2) and the shifted box (B3)."""
    width, height = row["image_size"]
    padded = get_padded_roi_bbox(SimpleNamespace(size=(width, height)), gt_box(row))
    side = max(padded[2] - padded[0], padded[3] - padded[1])
    crop_side = max(side, min(width, height))  # crop_roi upsamples a smaller crop to the shorter image side
    r_full = _scale((width, height), BUDGETS["low"])
    r_crop = crop_side / side * _scale((crop_side, crop_side), BUDGETS["low"])
    shifted = shifted_bbox((width, height), padded, random.Random(f"{SHIFT_SEED}:{row['sample_id']}"))
    return {
        "padded_box": list(padded),
        "crop_side": crop_side,
        "lowres_factor": min(1.0, r_full / r_crop),
        "shifted_box": list(shifted) if shifted else None,
    }


def _masked(base: Image.Image, box: Sequence[int]) -> Image.Image:
    masked = Image.new("RGB", base.size, GRAY)
    masked.paste(base.crop(tuple(box)), tuple(box[:2]))
    return masked


def build_images(row: dict, geometry: dict) -> dict[str, Image.Image]:
    """B2's single-image conditions at native size (not letterboxed)."""
    base = Image.open(row["image_path"]).convert("RGB")
    x1, y1, x2, y2 = geometry["padded_box"]
    oracle = crop_roi(base, gt_box(row))
    lowres = oracle
    if geometry["lowres_factor"] < 1:
        small = max(1, round(oracle.width * geometry["lowres_factor"]))
        lowres = oracle.resize((small, small), Image.Resampling.LANCZOS).resize(oracle.size, Image.Resampling.LANCZOS)
    boxed = base.copy()
    stroke = _stroke(max(base.size))
    ImageDraw.Draw(boxed).rectangle((x1 - stroke, y1 - stroke, x2 - 1 + stroke, y2 - 1 + stroke), outline=RED, width=stroke)
    images = {FULL: base, ORACLE: oracle, CROP_LOWRES: lowres, MASKED: _masked(base, geometry["padded_box"]), BOXED: boxed}
    if geometry["shifted_box"]:
        images[MASKED_SHIFTED] = _masked(base, geometry["shifted_box"])
    return images


def pixel_sha(image: Image.Image) -> str:
    return hashlib.sha256(f"{image.mode}:{image.size}".encode() + image.tobytes()).hexdigest()


def _hash_item(job: tuple[dict, dict]) -> tuple[str, dict[str, str]]:
    row, geometry = job
    return row["sample_id"], {name: pixel_sha(image) for name, image in build_images(row, geometry).items()}


def vstar_smoke_rows(study1_manifest: Path, vstar_root: Path) -> list[dict]:
    """B9: the first 10 direct-attribute rows of Study 1's primary stratum, with V*'s xywh boxes."""
    rows = [r for r in json.loads(Path(study1_manifest).read_text()) if r["stratum"] == "primary" and r["category"] == "direct_attributes"]
    out = []
    for row in rows[:SMOKE_ITEMS]:
        x, y, w, h = json.loads((Path(vstar_root) / Path(row["source_image"]).with_suffix(".json")).read_text())["bbox"][0]
        out.append(
            {
                "sample_id": row["sample_id"],
                "question": row["question"],
                "answer": row["answer_label"],
                "option_texts": dict(re.findall(r"^\(([A-Z])\) (.+)$", row["question"], flags=re.MULTILINE)),
                "gt_boxes": [[x, y, x + w, y + h]],
                "image_path": row["image_path"],
                "image_size": list(Image.open(row["image_path"]).size),
            }
        )
    return out


def calibration_ids(sample_ids: Sequence[str]) -> list[str]:
    ordered = sorted(sample_ids)
    return sorted(random.Random(CALIBRATION_SEED).sample(ordered, round(CALIBRATION_FRACTION * len(ordered))))


# ── Lock ─────────────────────────────────────────────────────────────────────

ROW_FIELDS = ("sample_id", "question", "answer", "option_texts", "gt_boxes", "image_path", "image_size")


def write_lock(lock_dir: Path, study2_lock_dir: Path, study2_digest: str, study1_manifest: Path, vstar_root: Path, preregs: Sequence[Path], workers: int = 12) -> str:
    study2 = load_study2_lock(study2_lock_dir, study2_digest)
    zoombench = [{k: r[k] for k in ROW_FIELDS} for r in study2.manifest if r["benchmark"] == ZOOMBENCH and r["stratum"] == "multiple_choice"]
    calibration = set(calibration_ids([r["sample_id"] for r in zoombench]))
    items = [{**r, "split": CALIBRATION if r["sample_id"] in calibration else EVALUATION} for r in zoombench]
    items += [{**r, "split": SMOKE} for r in vstar_smoke_rows(study1_manifest, vstar_root)]
    for item in items:
        item["image_sha256"] = sha256_file(Path(item["image_path"]))
        item["geometry"] = item_geometry(item)
    with ProcessPoolExecutor(workers) as pool:
        shas = dict(pool.map(_hash_item, [(item, item["geometry"]) for item in items], chunksize=4))
    for item in items:
        item["pixel_sha256"] = shas[item["sample_id"]]
    plan = {
        "schema": "aidan_vision.mechanism_whitebox_lock.v1",
        "model": MODEL,
        "revision": REVISION,
        "budgets": BUDGETS,
        "min_pixels": MIN_PIXELS,
        "seeds": {"calibration": CALIBRATION_SEED, "shift": SHIFT_SEED, "bootstrap": BOOTSTRAP_SEED},
        "n_sinks": N_SINKS,
        "steer_grid": steer_grid(),
        "smoke_steer": SMOKE_STEER,
        "evidence_quantile": EVIDENCE_QUANTILE,
        "study2_lock_digest": study2.digest,
        "preregs": {Path(p).name: sha256_file(Path(p)) for p in preregs},
        "items": items,
    }
    lock_dir = Path(lock_dir)
    lock_dir.mkdir(parents=True, exist_ok=False)
    atomic_write_json(lock_dir / "plan.json", plan)
    return sha256_file(lock_dir / "plan.json")


def load_lock(lock_dir: Path, digest: str) -> dict:
    observed = sha256_file(Path(lock_dir) / "plan.json")
    if observed != digest:
        raise ValueError(f"plan digest {observed} != expected {digest}")
    return json.loads((Path(lock_dir) / "plan.json").read_text())


# ── Readouts (pure) ──────────────────────────────────────────────────────────


def token_indices(grid: tuple[int, int], encoded: tuple[int, int], native: Sequence[int], box: Sequence[float]) -> list[int]:
    """B3: merged tokens (raster order) whose cell centre lies in `box`, scaled from native to encoded pixels."""
    rows, cols = grid
    sx, sy = encoded[0] / native[0], encoded[1] / native[1]
    x1, y1, x2, y2 = box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy
    inside = [r * cols + c for r in range(rows) for c in range(cols) if x1 <= (c + 0.5) * PATCH < x2 and y1 <= (r + 0.5) * PATCH < y2]
    if inside:
        return inside
    row = min(rows - 1, int((y1 + y2) / 2 // PATCH))
    col = min(cols - 1, int((x1 + x2) / 2 // PATCH))
    return [row * cols + col]


def distinguishing_tokens(option_tokens: dict[str, set[int]], gold: str) -> tuple[list[int], list[int]]:
    """B7: (T+, T-), each option's tokens that appear in no other option."""
    unique = {k: tokens - set().union(*(v for o, v in option_tokens.items() if o != k)) for k, tokens in option_tokens.items()}
    return sorted(unique[gold]), sorted(set().union(*(v for k, v in unique.items() if k != gold)))


def local_scores(lens: "torch.Tensor", n_plus: int) -> "torch.Tensor":
    """VELens eq. 1 per token: lens is (tokens, |T+| + |T-|) with T+ first; returns (tokens,)."""
    best = lens[:, :n_plus].max(dim=1, keepdim=True).values
    return (lens[:, n_plus:] < best).float().mean(dim=1)


def enrichment(attention: Sequence[float], target: Sequence[int]) -> float:
    """B6: target share of visual attention over target share of visual tokens."""
    total = sum(attention)
    return (sum(attention[i] for i in target) / total) / (len(target) / len(attention)) if total else float("nan")


def auc(scores: Sequence[float], labels: Sequence[bool]) -> float | None:
    """Mann-Whitney AUC from mid-ranks (ties count half)."""
    n_pos = sum(map(bool, labels))
    n_neg = len(labels) - n_pos
    if not n_pos or not n_neg:
        return None
    order = sorted(range(len(scores)), key=scores.__getitem__)
    ranks = [0.0] * len(scores)
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and scores[order[end + 1]] == scores[order[start]]:
            end += 1
        for i in order[start : end + 1]:
            ranks[i] = (start + end) / 2 + 1
        start = end + 1
    return (sum(r for r, y in zip(ranks, labels) if y) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


# ── Model ────────────────────────────────────────────────────────────────────


@dataclass
class Hooks:
    """One pass's interventions and recordings, read by the attention wrapper and layer hooks."""

    image: slice
    length: int
    block: list[int] | None = None  # absolute key positions hidden from text positions (M2)
    steer: list[int] | None = None  # absolute key positions boosted by beta (M3)
    steer_layers: frozenset[int] = frozenset()
    beta: float = 0.0
    attention: list | None = None  # per layer, last-position attention over image positions (M1)
    lens_ids: list[int] | None = None  # T+ then T- token ids (M5)
    lens: list | None = None
    _bias: dict = field(default_factory=dict)

    @property
    def text_start(self) -> int:
        return self.image.stop

    def bias(self, layer: int, like: "torch.Tensor") -> "torch.Tensor | None":
        import torch

        if self.block is None and self.steer is None:
            return None
        steered = self.steer is not None and layer in self.steer_layers
        if steered not in self._bias:
            low = torch.finfo(like.dtype).min
            mask = torch.full((self.length, self.length), low, dtype=like.dtype, device=like.device).triu(1)
            if self.block is not None:
                mask[self.text_start :, self.block] = low
            if steered:
                mask[self.text_start :, self.steer] += self.beta
            self._bias[steered] = mask[None, None]
        return self._bias[steered]


_ACTIVE: Hooks | None = None


class WhiteBox:
    def __init__(self) -> None:
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        from transformers.integrations.sdpa_attention import repeat_kv, sdpa_attention_forward
        from transformers.modeling_utils import AttentionInterface
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLAttention

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL, revision=REVISION, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to("cuda").eval()
        text = self.model.model.language_model
        self.n_layers = len(text.layers)
        self.norm = text.norm
        self.lm_head = self.model.lm_head.weight
        self.image_token = self.model.config.image_token_id

        def attention(module, query, key, value, attention_mask, **kwargs):
            hooks = _ACTIVE
            if hooks is None or not isinstance(module, Qwen2_5_VLAttention):
                return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)
            bias = hooks.bias(module.layer_idx, query)
            if hooks.attention is not None:
                scores = (query[:, :, -1:] @ repeat_kv(key, module.num_key_value_groups).transpose(-1, -2)).float() * kwargs["scaling"]
                if bias is not None:
                    scores = scores + bias[..., -1:, :].float()
                hooks.attention.append(scores.softmax(-1).mean(1)[0, 0, hooks.image].cpu())
            return sdpa_attention_forward(module, query, key, value, attention_mask if bias is None else bias, **kwargs)

        AttentionInterface.register("sdpa", attention)

        def lens_hook(_module, _inputs, output):
            hooks = _ACTIVE
            if hooks is not None and hooks.lens_ids is not None:
                hidden = (output[0] if isinstance(output, tuple) else output)[0, hooks.image]
                hooks.lens.append((self.norm(hidden) @ self.lm_head[hooks.lens_ids].T).float().cpu())

        for layer in text.layers:
            layer.register_forward_hook(lens_hook)

    def encode(self, image: Image.Image, question: str, budget: int) -> dict:
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        tensors = self.processor(
            text=[prompt], images=[image], images_kwargs={"size": {"shortest_edge": MIN_PIXELS, "longest_edge": budget}}, return_tensors="pt"
        ).to("cuda")
        positions = (tensors["input_ids"][0] == self.image_token).nonzero().flatten().tolist()
        _, grid_h, grid_w = tensors["image_grid_thw"][0].tolist()
        return {
            "tensors": tensors,
            "image": slice(positions[0], positions[-1] + 1),
            "length": tensors["input_ids"].shape[1],
            "grid": (grid_h // 2, grid_w // 2),
            "encoded": (grid_w * 14, grid_h * 14),
            "native": image.size,
        }

    def letter_ids(self, row: dict) -> list[int]:
        return [self.processor.tokenizer.convert_tokens_to_ids(letter) for letter in sorted(row["option_texts"])]

    def option_tokens(self, row: dict) -> dict[str, set[int]]:
        tokenizer = self.processor.tokenizer
        return {k: set(tokenizer.encode(text, add_special_tokens=False)) | set(tokenizer.encode(" " + text, add_special_tokens=False)) for k, text in row["option_texts"].items()}

    def image_embeds(self, encoded: dict) -> "torch.Tensor":
        with self.torch.inference_mode():
            t = encoded["tensors"]
            return self.model.model.get_image_features(t["pixel_values"], t["image_grid_thw"]).pooler_output[0]

    @contextmanager
    def patched(self, indices: list[int], donor: "torch.Tensor") -> Iterator[None]:
        """M4: replace the image embeddings at `indices` (merged-token raster order) with the donor's."""
        inner = self.model.model
        original = inner.get_image_features

        def get_image_features(pixel_values, image_grid_thw=None, **kwargs):
            out = original(pixel_values, image_grid_thw, **kwargs)
            embeds = out.pooler_output[0].clone()
            embeds[indices] = donor[indices].to(embeds.dtype)
            out.pooler_output = (embeds,)
            return out

        inner.get_image_features = get_image_features
        try:
            yield
        finally:
            del inner.get_image_features

    def answer(self, encoded: dict, row: dict, hooks: Hooks | None = None) -> dict:
        global _ACTIVE
        _ACTIVE = hooks
        try:
            with self.torch.inference_mode():
                logits = self.model(**encoded["tensors"], use_cache=False, logits_to_keep=1).logits[0, -1].float()
        finally:
            _ACTIVE = None
        letters = sorted(row["option_texts"])
        scores = logits[self.letter_ids(row)].tolist()
        prediction = letters[max(range(len(letters)), key=scores.__getitem__)]
        return {"prediction": prediction, "correct": prediction == row["answer"], "letter_logits": scores}


# ── Per-item pipeline ────────────────────────────────────────────────────────


def _positions(encoded: dict, indices: Sequence[int]) -> list[int]:
    return [encoded["image"].start + i for i in indices]


def _region(encoded: dict, box: Sequence[float] | None) -> list[int] | None:
    return None if box is None else token_indices(encoded["grid"], encoded["encoded"], encoded["native"], box)


def run_item(wb: WhiteBox, item: dict, budget_name: str, phase: str, selection: dict | None) -> dict:
    budget = BUDGETS[budget_name]
    geometry = item["geometry"]
    images = build_images(item, geometry)
    mismatched = [name for name, image in images.items() if pixel_sha(image) != item["pixel_sha256"][name]]
    if mismatched:
        raise ValueError(f"{item['sample_id']}: images differ from the lock: {mismatched}")
    started = time.perf_counter()
    encoded = {name: wb.encode(images[name], item["question"], budget) for name in images}
    full = encoded[FULL]
    target, shifted = _region(full, geometry["padded_box"]), _region(full, geometry["shifted_box"])
    n_visual = full["image"].stop - full["image"].start
    layers = windows(wb.n_layers)
    plus, minus = distinguishing_tokens(wb.option_tokens(item), item["answer"])
    lens_ids = plus + minus if plus and minus else None

    def hooks(enc: dict, **kwargs) -> Hooks:
        return Hooks(enc["image"], enc["length"], **kwargs)

    record: dict = {"sample_id": item["sample_id"], "budget": budget_name, "phase": phase, "split": item["split"]}
    record["geometry"] = {
        "grid": {name: list(enc["grid"]) for name, enc in encoded.items()},
        "n_visual": n_visual,
        "n_target": len(target),
        "n_shifted": len(shifted) if shifted else None,
        "lens_tokens": [len(plus), len(minus)],
    }
    answers, attention, lens = {}, {}, {}
    for name in CONDITIONS:
        enc = encoded[name]
        h = hooks(enc, attention=[] if name in (FULL, MASKED, BOXED) else None, lens_ids=lens_ids if name in (FULL, ORACLE, MASKED) else None, lens=[])
        answers[name] = wb.answer(enc, item, h)
        if h.attention is not None:
            attention[name] = [a.tolist() for a in h.attention]
        if lens_ids is not None and h.lens:
            lens[name] = h.lens
    mean_attention = [sum(layer[i] for layer in attention[FULL]) / wb.n_layers for i in range(n_visual)]
    sinks = sorted(sorted(range(n_visual), key=mean_attention.__getitem__, reverse=True)[:N_SINKS])
    sink_set = set(sinks)
    record["sinks"] = {"indices": sinks, "attention_share": sum(mean_attention[i] for i in sinks) / sum(mean_attention)}
    record["m1_enrichment"] = {name: [enrichment(layer, target) for layer in attention[name]] for name in attention}
    if lens:
        regions = {"target": target, **({"shifted": shifted} if shifted else {})}
        record["m5_scores"] = {}
        for name, per_layer in lens.items():
            scores = [local_scores(layer, len(plus)) for layer in per_layer]
            if name == ORACLE:
                record["m5_scores"][name] = {"target": [s.max().item() for s in scores]}
            else:
                record["m5_scores"][name] = {region: [s[idx].max().item() for s in scores] for region, idx in regions.items()}

    def isolate(region: list[int]) -> dict:
        keep = set(region) | sink_set
        return wb.answer(full, item, hooks(full, block=_positions(full, [i for i in range(n_visual) if i not in keep])))

    def steer(region: list[int], window: str, beta: float) -> dict:
        cols = _positions(full, [i for i in region if i not in sink_set])
        return wb.answer(full, item, hooks(full, steer=cols, steer_layers=frozenset(layers[window]), beta=beta))

    def patch(region: list[int], donor_name: str) -> dict:
        with wb.patched(region, wb.image_embeds(encoded[donor_name])):
            return wb.answer(full, item)

    answers["iso_target"] = isolate(target)
    answers["patch_target"] = patch(target, MASKED)
    if phase == CALIBRATION:
        record["m3_grid"] = {f"{w}:{b}": steer(target, w, b) for w, b in steer_grid()}
    window, beta = SMOKE_STEER if phase == SMOKE else (selection["m3"]["window"], selection["m3"]["beta"]) if phase == EVALUATION else (None, None)
    if window:
        answers["steer_target"] = steer(target, window, beta)
    if shifted:
        answers["iso_shifted"] = isolate(shifted)
        answers["patch_shifted"] = patch(shifted, MASKED_SHIFTED)
        if window:
            answers["steer_shifted"] = steer(shifted, window, beta)
    if phase == SMOKE:
        with wb.patched(target, wb.image_embeds(full)):
            identity = wb.answer(full, item)
        record["checks"] = {
            "grid_matches_smart_resize": all(list(enc["encoded"]) == list(encoded_size(images[name].size, budget)) for name, enc in encoded.items()),
            "patch_identity_max_abs": max(abs(a - b) for a, b in zip(identity["letter_logits"], answers[FULL]["letter_logits"])),
            "isolation_changes_logits": answers["iso_target"]["letter_logits"] != answers[FULL]["letter_logits"],
            "steering_changes_logits": answers["steer_target"]["letter_logits"] != answers[FULL]["letter_logits"],
        }
    record["answers"] = answers
    record["seconds"] = time.perf_counter() - started
    return record


# ── Selection on calibration (B5-B7) ─────────────────────────────────────────


def _window_mean(values: Sequence[float], layer_ids: Sequence[int]) -> float:
    return sum(values[i] for i in layer_ids) / len(layer_ids)


def select(records: list[dict], n_layers: int) -> dict:
    layers = windows(n_layers)
    grid = steer_grid()
    accuracy = {f"{w}:{b}": sum(r["m3_grid"][f"{w}:{b}"]["correct"] for r in records) / len(records) for w, b in grid}
    window, beta = max(grid, key=lambda s: (accuracy[f"{s[0]}:{s[1]}"], -grid.index(s)))
    correct = [r["answers"][FULL]["correct"] for r in records]
    m1_auc = {name: auc([_window_mean(r["m1_enrichment"][FULL], ids) for r in records], correct) for name, ids in layers.items()}
    m1_window = max(WINDOW_NAMES, key=lambda n: (m1_auc[n] or 0.0, -WINDOW_NAMES.index(n)))
    lensed = [r for r in records if "m5_scores" in r and "shifted" in r["m5_scores"][FULL]]
    gap = {
        name: sum(_window_mean(r["m5_scores"][FULL]["target"], ids) - _window_mean(r["m5_scores"][FULL]["shifted"], ids) for r in lensed) / len(lensed)
        for name, ids in layers.items()
    }
    m5_window = max(WINDOW_NAMES, key=lambda n: (gap[n], -WINDOW_NAMES.index(n)))
    tau = _percentile([_window_mean(r["m5_scores"][FULL]["shifted"], layers[m5_window]) for r in lensed], EVIDENCE_QUANTILE)
    return {
        "m3": {"window": window, "beta": beta, "accuracy": accuracy},
        "m1": {"window": m1_window, "auc": m1_auc},
        "m5": {"window": m5_window, "tau": tau, "target_minus_shifted": gap, "n_items": len(lensed)},
        "n_items": len(records),
        "sinks_attention_share_median": _percentile([r["sinks"]["attention_share"] for r in records], 0.5),
    }


# ── Analysis (B8) ────────────────────────────────────────────────────────────


def _rows(records: list[dict]) -> list[dict]:
    return [{"sample_id": r["sample_id"], "condition": c, "correct": a["correct"]} for r in records for c, a in r["answers"].items()]


def _ratio(records: list[dict], numerator: tuple[str, str], denominator: tuple[str, str], seed: int) -> dict:
    """(num_left - num_right) / (den_left - den_right) in mean accuracy, with a paired bootstrap CI over items."""
    paired = [r["answers"] for r in records if all(c in r["answers"] for c in (*numerator, *denominator))]

    def value(sample: Sequence[dict]) -> float | None:
        diff = lambda pair: sum(a[pair[0]]["correct"] - a[pair[1]]["correct"] for a in sample)  # noqa: E731
        den = diff(denominator)
        return diff(numerator) / den if den else None

    rng = random.Random(seed)
    draws = [v for v in (value([rng.choice(paired) for _ in paired]) for _ in range(RESAMPLES)) if v is not None]
    return {"estimate": value(paired), "ci95": [_percentile(draws, 0.025), _percentile(draws, 0.975)], "n_items": len(paired)}


def _contrast_or_none(rows: list[dict], left: str, right: str, seed: int) -> dict | None:
    present = {r["condition"] for r in rows}
    return _contrast(rows, left, right, seed) if {left, right} <= present else None


def _supported(c: dict | None) -> bool:
    return c is not None and c["difference"] >= SUPPORT and c["ci95"][0] > 0


def analyze_budget(records: list[dict], selection: dict, n_layers: int, seed: int) -> dict:
    rows = _rows(records)
    contrast = lambda left, right, k: _contrast_or_none(rows, left, right, seed + k)  # noqa: E731
    gate = contrast(ORACLE, FULL, 0)
    gate_passed = _supported(gate)
    iso = contrast("iso_target", FULL, 1)
    recovery = _ratio(records, ("iso_target", FULL), (ORACLE, FULL), seed + 2)
    masked_recovery = _ratio(records, (MASKED, FULL), (ORACLE, FULL), seed + 3)
    if recovery["estimate"] is not None and recovery["estimate"] >= 0.5 and iso and iso["ci95"][0] > 0:
        h19 = "supported"
    elif recovery["estimate"] is not None and recovery["estimate"] <= 0.10 and (masked_recovery["estimate"] or 0) <= 0.10:
        h19 = "information_missing"
    else:
        h19 = "inconclusive"
    steering = contrast("steer_target", "steer_shifted", 4)
    h20 = "supported" if _supported(steering) else "falsified" if steering and _matched(steering) else "inconclusive"
    layers = windows(n_layers)
    m1_ids = layers[selection["m1"]["window"]]
    m5_ids, tau = layers[selection["m5"]["window"]], selection["m5"]["tau"]
    lensed = [r for r in records if "m5_scores" in r]
    evidence = {r["sample_id"]: _window_mean(r["m5_scores"][FULL]["target"], m5_ids) >= tau for r in lensed}
    errors = [r for r in lensed if not r["answers"][FULL]["correct"] and "steer_target" in r["answers"]]
    stratified = {
        label: {
            "n": len(group := [r for r in errors if evidence[r["sample_id"]] == positive]),
            "corrected_by_steering": sum(r["answers"]["steer_target"]["correct"] for r in group) / len(group) if group else None,
        }
        for label, positive in (("evidence_positive", True), ("evidence_negative", False))
    }
    accuracy = {c: sum(r["correct"] for r in rows if r["condition"] == c) / sum(r["condition"] == c for r in rows) for c in sorted({r["condition"] for r in rows})}
    rng = random.Random(seed + 9)
    scores = [(_window_mean(r["m1_enrichment"][FULL], m1_ids), r["answers"][FULL]["correct"]) for r in records]
    auc_draws = [a for a in (auc(*zip(*[rng.choice(scores) for _ in scores])) for _ in range(1000)) if a is not None]
    return {
        "n_items": len(records),
        "accuracy": accuracy,
        "gate_g": {"contrast": gate, "passed": gate_passed},
        "H19": {"decision": h19 if gate_passed else f"descriptive ({h19})", "iso_minus_full": iso, "recovery": recovery, "masked_recovery": masked_recovery,
                "iso_shifted_minus_full": contrast("iso_shifted", FULL, 5)},
        "H20": {"decision": h20 if gate_passed else f"descriptive ({h20})", "steer_target_minus_shifted": steering,
                "steer_minus_full": contrast("steer_target", FULL, 6), "gap_recovered": _ratio(records, ("steer_target", FULL), (ORACLE, FULL), seed + 7)},
        "H21": {"encoder_clutter": contrast("patch_target", "patch_shifted", 8), "llm_clutter": iso, "patch_target_minus_full": contrast("patch_target", FULL, 10)},
        "M1": {
            "window": selection["m1"]["window"],
            "mean_by_layer": {c: [sum(r["m1_enrichment"][c][l] for r in records) / len(records) for l in range(n_layers)] for c in (FULL, MASKED, BOXED)},
            "auc_full": auc(*zip(*scores)),
            "auc_ci95": [_percentile(auc_draws, 0.025), _percentile(auc_draws, 0.975)],
        },
        "M5": {
            "window": selection["m5"]["window"],
            "tau": tau,
            "n_items": len(lensed),
            "excluded_no_distinguishing_tokens": len(records) - len(lensed),
            "evidence_positive_rate": {
                c: sum(_window_mean(r["m5_scores"][c]["target"], m5_ids) >= tau for r in lensed) / len(lensed) for c in (FULL, ORACLE, MASKED)
            } if lensed else None,
            "mean_by_layer": {
                f"{c}:{region}": [sum(r["m5_scores"][c][region][l] for r in group) / len(group) for l in range(n_layers)]
                for c in (FULL, ORACLE, MASKED)
                for region in (("target",) if c == ORACLE else ("target", "shifted"))
                if (group := [r for r in lensed if region in r["m5_scores"][c]])
            },
            "steering_by_evidence": stratified,
        },
        "descriptive": {
            "lowres_minus_masked": contrast(CROP_LOWRES, MASKED, 11),
            "oracle_minus_lowres": contrast(ORACLE, CROP_LOWRES, 12),
            "boxed_minus_full": contrast(BOXED, FULL, 13),
            "masked_minus_boxed": contrast(MASKED, BOXED, 14),
            "items_without_shifted_box": sum(r["geometry"]["n_shifted"] is None for r in records),
            "sinks_attention_share_median": _percentile([r["sinks"]["attention_share"] for r in records], 0.5),
        },
        "gpu_seconds": sum(r["seconds"] for r in records),
    }


# ── Gate ─────────────────────────────────────────────────────────────────────


def check_smoke(lock: dict, run_root: Path) -> dict:
    errors = []
    smoke = [i for i in lock["items"] if i["split"] == SMOKE]
    for budget in BUDGETS:
        steered = False
        for item in smoke:
            path = Path(run_root) / SMOKE / budget / f"{_key(item['sample_id'])}.json"
            if not path.exists():
                errors.append(f"{budget}/{item['sample_id']}: missing")
                continue
            record = _read(path)
            checks = record["checks"]
            if not checks["grid_matches_smart_resize"]:
                errors.append(f"{budget}/{item['sample_id']}: grid differs from smart_resize")
            if checks["patch_identity_max_abs"] > PATCH_TOLERANCE:
                errors.append(f"{budget}/{item['sample_id']}: identity patch moved logits by {checks['patch_identity_max_abs']}")
            if not checks["isolation_changes_logits"]:
                errors.append(f"{budget}/{item['sample_id']}: isolation left the logits unchanged")
            steered |= checks["steering_changes_logits"]
            if record["geometry"]["n_target"] < 1:
                errors.append(f"{budget}/{item['sample_id']}: no target tokens")
        # A one-token target at the smoke beta can move the letter logits by less than bf16 resolution.
        if not steered:
            errors.append(f"{budget}: steering left the logits unchanged on every smoke item")
    vram_path = Path(run_root) / SMOKE / "vram.json"
    vram = _read(vram_path) if vram_path.exists() else None
    if vram is None or vram["total_mib"] - vram["used_mib"] < MIN_HEADROOM_MIB:
        errors.append(f"VRAM headroom below {MIN_HEADROOM_MIB} MiB: {vram}")
    return {"schema": "aidan_vision.mechanism_whitebox_gate.v1", "passed": not errors, "errors": errors, "implementation_sha256": sha256_file(Path(__file__)), "vram": vram}


# ── CLI ──────────────────────────────────────────────────────────────────────


def _records(run_root: Path, phase: str, budget: str) -> list[dict]:
    return [_read(p) for p in sorted((Path(run_root) / phase / budget).glob("*.json"))]


def run(lock: dict, run_root: Path, phase: str, budgets: Sequence[str]) -> None:
    run_root = Path(run_root)
    if phase != SMOKE:
        gate = _read(run_root / "smoke_gate.json") if (run_root / "smoke_gate.json").exists() else {}
        if gate.get("passed") is not True or gate.get("implementation_sha256") != sha256_file(Path(__file__)):
            raise SystemExit("calibration and evaluation need a passing smoke gate for this implementation")
    split = {SMOKE: SMOKE, CALIBRATION: CALIBRATION, EVALUATION: EVALUATION}[phase]
    items = [i for i in lock["items"] if i["split"] == split]
    wb = WhiteBox()
    for budget in budgets:
        selection = None
        if phase == EVALUATION:
            selection_path = run_root / f"selection_{budget}.json"
            selection = _read(selection_path)
        out = run_root / phase / budget
        out.mkdir(parents=True, exist_ok=True)
        atomic_write_json(
            run_root / "run_headers" / f"{phase}_{budget}_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}.json",
            {"implementation_sha256": sha256_file(Path(__file__)), "selection_sha256": sha256_file(run_root / f"selection_{budget}.json") if selection else None,
             "provenance": _provenance(sys.argv[1:])},
        )
        for item in items:
            path = out / f"{_key(item['sample_id'])}.json"
            if not path.exists():
                atomic_write_json(path, run_item(wb, item, budget, phase, selection))
        if phase == SMOKE and budget == "high":
            used = next(g for g in gpu_memory() if g["index"] == GPU_INDEX)
            atomic_write_json(run_root / SMOKE / "vram.json", {**used, "torch_max_reserved_mib": wb.torch.cuda.max_memory_reserved() // 2**20})


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Study 3 Part B white-box study")
    commands = parser.add_subparsers(dest="command", required=True)
    lock_parser = commands.add_parser("lock")
    for flag in ("--study2-lock-dir", "--study1-manifest", "--vstar-root", "--output-dir"):
        lock_parser.add_argument(flag, required=True, type=Path)
    lock_parser.add_argument("--study2-lock-digest", required=True)
    lock_parser.add_argument("--prereg", required=True, type=Path, action="append")
    for name in ("run", "gate", "select", "analyze"):
        sub = commands.add_parser(name)
        sub.add_argument("--lock-dir", required=True, type=Path)
        sub.add_argument("--lock-digest", required=True)
        sub.add_argument("--output-dir", required=True, type=Path)
        if name == "run":
            sub.add_argument("--phase", required=True, choices=(SMOKE, CALIBRATION, EVALUATION))
        if name in ("run", "select"):
            sub.add_argument("--budget", choices=tuple(BUDGETS))
    args = parser.parse_args(argv)
    if args.command == "lock":
        digest = write_lock(args.output_dir, args.study2_lock_dir, args.study2_lock_digest, args.study1_manifest, args.vstar_root, args.prereg)
        print(f"lock written to {args.output_dir}; digest {digest}")
        return 0
    lock = load_lock(args.lock_dir, args.lock_digest)
    run_root = Path(args.output_dir).resolve()
    if args.command == "run":
        run(lock, run_root, args.phase, tuple(BUDGETS) if args.phase == SMOKE or args.budget is None else (args.budget,))
    elif args.command == "gate":
        gate = check_smoke(lock, run_root)
        atomic_write_json(run_root / "smoke_gate.json", gate)
        print(json.dumps({"passed": gate["passed"], "errors": gate["errors"], "vram": gate["vram"]}, indent=2))
        return 0 if gate["passed"] else 1
    elif args.command == "select":
        n_calibration = sum(i["split"] == CALIBRATION for i in lock["items"])
        records = _records(run_root, CALIBRATION, args.budget)
        if len(records) != n_calibration:
            raise SystemExit(f"calibration incomplete: {len(records)}/{n_calibration}")
        selection_path = run_root / f"selection_{args.budget}.json"
        if selection_path.exists():
            raise SystemExit(f"{selection_path} exists; selection is frozen once written")
        atomic_write_json(selection_path, select(records, n_layers=len(records[0]["m1_enrichment"][FULL])))
        print(f"selection written to {selection_path}")
    else:
        n_evaluation = sum(i["split"] == EVALUATION for i in lock["items"])
        result = {"schema": "aidan_vision.mechanism_whitebox_analysis.v1"}
        for index, budget in enumerate(BUDGETS):
            records = _records(run_root, EVALUATION, budget)
            if len(records) != n_evaluation:
                result[budget] = None
                continue
            n_layers = len(records[0]["m1_enrichment"][FULL])
            result[budget] = analyze_budget(records, _read(run_root / f"selection_{budget}.json"), n_layers, BOOTSTRAP_SEED + 1000 * index)
        atomic_write_json(run_root / "analysis.json", result)
        print("analysis written: " + ", ".join(f"{b} {'done' if result[b] else 'pending'}" for b in BUDGETS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
