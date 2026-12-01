"""Local VLM backend — Qwen2.5-VL / Qwen3-VL via HuggingFace transformers for bounding-box detection."""

from __future__ import annotations

import gc
import json
import os
import traceback
from pathlib import Path

import torch
from PIL import Image

from .._debug import dlog, debug_enabled
from ..model_lock import DETECTOR_MAX_NEW_TOKENS
from ..roi import BBox, parse_bounding_box_json, crop_roi
from . import GROUNDING_SYSTEM, GROUNDING_TEXT, BBoxConvention, ROIResult, box_to_pixels


def _generation_kwargs(
    max_new_tokens: int = DETECTOR_MAX_NEW_TOKENS,
) -> dict:
    return {"max_new_tokens": max_new_tokens, "do_sample": False}


def _auto_vl_causal_lm():
    """Transformers v5 removed ``AutoModelForVision2Seq``; use ``AutoModelForImageTextToText``."""
    try:
        from transformers import AutoModelForImageTextToText

        return AutoModelForImageTextToText # transformers version 5.5
    except ImportError:
        from transformers import AutoModelForVision2Seq

        return AutoModelForVision2Seq # transformers version <5


def _fp8_hub_dequantize_kw(
    model_id: str,
    *,
    trust_remote_code: bool,
    revision: str | None = None,
    local_files_only: bool = False,
) -> dict:
    """Pre-quantized HF FP8 checkpoints use FP8Linear + Triton hub kernels at inference.

    If ``kernels``/Triton cannot load ``finegrained-fp8``, generation fails. Merging
    ``FineGrainedFP8Config(dequantize=True)`` dequantizes weights to BF16 at load time
    and keeps plain ``nn.Linear`` modules (see ``replace_with_fp8_linear`` in transformers).

    Set ``AIDAN_VISION_FP8_USE_KERNELS=1`` to skip this and use native FP8 inference
    when your environment has working hub kernels.
    """
    if os.environ.get("AIDAN_VISION_FP8_USE_KERNELS", "").strip() in ("1", "true", "yes"):
        return {}
    try:
        from transformers import AutoConfig
        from transformers.utils.quantization_config import FineGrainedFP8Config
    except ImportError:
        return {}
    try:
        cfg = AutoConfig.from_pretrained(
            model_id,
            trust_remote_code=trust_remote_code,
            revision=revision,
            local_files_only=local_files_only,
        )
    except Exception:
        return {}
    qc = getattr(cfg, "quantization_config", None)
    if qc is None:
        return {}
    method = qc.get("quant_method") if isinstance(qc, dict) else getattr(qc, "quant_method", None)
    if getattr(method, "value", method) != "fp8":
        return {}
    return {"quantization_config": FineGrainedFP8Config(dequantize=True)}


def _decoder_num_hidden_layers(config: object) -> int:
    """VLMs often nest LM depth under ``text_config`` (e.g. Qwen3-VL); plain LMs use top-level."""
    n = getattr(config, "num_hidden_layers", None)
    if n is not None:
        return int(n)
    text_cfg = getattr(config, "text_config", None)
    if text_cfg is not None:
        n = getattr(text_cfg, "num_hidden_layers", None)
        if n is not None:
            return int(n)
    raise AttributeError(
        f"Cannot infer num_hidden_layers for attention layers from {type(config).__name__}"
    )


def _parse_attention_layer_indices(n_layers: int, spec: str) -> list[int]:
    spec = (spec or "-1").strip()
    if spec == "-1":
        return [n_layers - 1]
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        i = int(part)
        if i < 0:
            i += n_layers
        if 0 <= i < n_layers:
            out.append(i)
    return sorted(set(out)) if out else [n_layers - 1]


class LocalVLM:
    def __init__(
        self,
        model: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        *,
        revision: str | None = None,
        local_files_only: bool = False,
        attention_run_dir: Path | None = None,
        attention_layers: str = "-1",
        max_pixels: int | None = None,
        bbox_convention: BBoxConvention = "qwen25_absolute",
    ) -> None:
        from transformers import AutoProcessor

        self.model_id = model
        self.max_pixels = max_pixels
        self.bbox_convention = bbox_convention
        self._attention_run_dir = Path(attention_run_dir) if attention_run_dir else None
        self._attention_layer_spec = attention_layers
        trust = True
        load_kw = dict(
            torch_dtype="auto",
            device_map="auto",
            trust_remote_code=trust,
            revision=revision,
            local_files_only=local_files_only,
        )
        fp8_dequant_load = _fp8_hub_dequantize_kw(
            model,
            trust_remote_code=trust,
            revision=revision,
            local_files_only=local_files_only,
        )
        load_kw.update(fp8_dequant_load)
        if load_kw.get("quantization_config") is not None and debug_enabled():
            dlog(
                "VLM load: FP8 hub checkpoint — merging FineGrainedFP8Config(dequantize=True); "
                "set AIDAN_VISION_FP8_USE_KERNELS=1 to use native FP8 kernels instead."
            )
        self._model = _auto_vl_causal_lm().from_pretrained(model, **load_kw)
        # Hub FP8 dequantize writes float32 tensors; ``torch_dtype=auto`` keeps LM activations in bf16 → matmul mismatch.
        if fp8_dequant_load:
            self._model = self._model.to(torch.bfloat16)
            if debug_enabled():
                dlog("VLM load: cast model to torch.bfloat16 after FP8 dequantize.")
        self._processor = AutoProcessor.from_pretrained(
            model,
            trust_remote_code=True,
            revision=revision,
            local_files_only=local_files_only,
        )
        processor_max = getattr(self._processor.image_processor, "max_pixels", None) or (
            self._processor.image_processor.size["longest_edge"]
        )
        if bbox_convention == "qwen25_absolute" and max_pixels not in (None, processor_max):
            # _normalize_bbox maps boxes through the processor's grid; both resizes must agree.
            raise ValueError(f"max_pixels={max_pixels} != processor max_pixels={processor_max}")
        n_layers = _decoder_num_hidden_layers(self._model.config)
        self._attention_layer_indices = (
            _parse_attention_layer_indices(n_layers, attention_layers)
            if self._attention_run_dir
            else []
        )
        self._roi_call_seq = 0

    def release(self) -> None:
        """Drop HF weights and release CUDA allocations (call between runs in one process)."""
        self._model = None  # type: ignore[assignment]
        self._processor = None  # type: ignore[assignment]
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _image_token_id(self) -> int:
        tid = getattr(self._processor, "image_token_id", None)
        if tid is not None:
            return int(tid)
        return int(self._processor.tokenizer.convert_tokens_to_ids("<|image_pad|>"))

    def _save_vlm_attention(
        self,
        inputs,
        gen_out,
        *,
        call_dir: Path,
        prompt: str,
        image_hw: tuple[int, int],
    ) -> None:
        import numpy as np

        atts = getattr(gen_out, "attentions", None)
        if not atts:
            meta = {
                "schema": "aidan_vision.vlm_attention.v1",
                "error": "Model did not return attentions (output_attentions unsupported or disabled).",
                "model_id": self.model_id,
                "prompt": prompt,
            }
            call_dir.mkdir(parents=True, exist_ok=True)
            (call_dir / "meta.json").write_text(json.dumps(meta, indent=2))
            return

        ids = inputs.input_ids[0]
        img_tok = self._image_token_id()
        img_positions = (ids == img_tok).nonzero(as_tuple=True)[0]
        if img_positions.numel() == 0:
            call_dir.mkdir(parents=True, exist_ok=True)
            (call_dir / "meta.json").write_text(
                json.dumps(
                    {
                        "schema": "aidan_vision.vlm_attention.v1",
                        "error": "No image token ids matched in input_ids.",
                        "image_token_id": img_tok,
                        "model_id": self.model_id,
                    },
                    indent=2,
                )
            )
            return

        layer_pick = self._attention_layer_indices
        prefill_layers: list[torch.Tensor] = []
        decode_per_step: list[torch.Tensor] = []

        for step_idx, step_layers in enumerate(atts):
            layer_rows: list[torch.Tensor] = []
            for li in layer_pick:
                t = step_layers[li].float()[0].mean(dim=0)  # (Q, K)
                last_q = t[-1]
                layer_rows.append(last_q.index_select(0, img_positions.to(last_q.device)))
            stacked = torch.stack(layer_rows, dim=0)  # (L, n_img)
            if step_idx == 0:
                prefill_layers = stacked
            else:
                decode_per_step.append(stacked)

        prefill_np = prefill_layers.detach().cpu().numpy().astype("float16")
        if decode_per_step:
            decode_np = torch.stack(decode_per_step, dim=1).detach().cpu().numpy().astype("float16")
        else:
            decode_np = np.zeros((len(layer_pick), 0, img_positions.numel()), dtype=np.float16)

        merge_size = int(getattr(self._processor.image_processor, "merge_size", 2))
        grid = inputs["image_grid_thw"] if "image_grid_thw" in inputs else None
        grid_list = grid.detach().cpu().tolist() if grid is not None else None

        call_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            call_dir / "attention.npz",
            prefill_last_query_to_image=prefill_np,
            decode_last_query_to_image=decode_np,
        )

        meta = {
            "schema": "aidan_vision.vlm_attention.v1",
            "model_id": self.model_id,
            "prompt": prompt,
            "image_hw_wh": [int(image_hw[0]), int(image_hw[1])],
            "image_token_id": img_tok,
            "merge_size": merge_size,
            "patch_px": 14,
            "layer_indices_saved": layer_pick,
            "prefill_input_len": int(inputs.input_ids.shape[1]),
            "n_image_tokens": int(img_positions.numel()),
            "image_token_positions": img_positions.detach().cpu().tolist(),
            "image_grid_thw": grid_list,
            "description": (
                "Arrays are causal-LM softmax attention from the last query position at each forward "
                "step, restricted to key positions that use <|image_pad|> (Qwen2.5-VL / Qwen3-VL). "
                "These are token-level weights, not native per-pixel maps: reshape using image_grid_thw "
                "and merge_size to align with the vision patch grid, then upsample to pixels."
            ),
            "npz": {
                "prefill_last_query_to_image": [len(layer_pick), int(img_positions.numel())],
                "decode_last_query_to_image": [
                    len(layer_pick),
                    int(decode_np.shape[1]),
                    int(img_positions.numel()),
                ],
            },
            "llm_attention_note": (
                "Agent LLM (e.g. gemma_server.py + ExLlamaV3) is called over HTTP; ExLlama "
                "Generator.generate does not return attention weights. Capture LLM attention only "
                "with a transformers-native inference path or custom server hooks."
            ),
        }
        (call_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    def _generate(
        self,
        messages: list[dict],
        max_new_tokens: int = DETECTOR_MAX_NEW_TOKENS,
    ) -> str:
        from qwen_vl_utils import process_vision_info

        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        # Resize on the processor's own patch grid (14 px for Qwen2.5-VL, 16 px for Qwen3-VL).
        image_inputs, video_inputs = process_vision_info(
            messages, image_patch_size=self._processor.image_processor.patch_size
        )
        if debug_enabled():
            ni = 0 if image_inputs is None else (len(image_inputs) if hasattr(image_inputs, "__len__") else 1)
            nv = 0 if video_inputs is None else (len(video_inputs) if hasattr(video_inputs, "__len__") else 1)
            dlog(
                f"VLM generate: model={self.model_id!r} chat_template_len={len(text)} "
                f"images={ni} videos={nv}"
            )
        inputs = self._processor(
            text=[text], images=image_inputs, videos=video_inputs,
            padding=True, return_tensors="pt",
        ).to("cuda")
        if debug_enabled():
            dlog(f"VLM generate: input_ids shape={tuple(inputs.input_ids.shape)}")

        attn_ctx = getattr(self, "_attention_save_ctx", None)

        try:
            with torch.no_grad():
                if attn_ctx is not None:
                    gen_out = self._model.generate(
                        **inputs,
                        **_generation_kwargs(max_new_tokens),
                        output_attentions=True,
                        return_dict_in_generate=True,
                    )
                    ids = gen_out.sequences
                    self._save_vlm_attention(
                        inputs,
                        gen_out,
                        call_dir=attn_ctx["call_dir"],
                        prompt=attn_ctx["prompt"],
                        image_hw=attn_ctx["image_hw"],
                    )
                else:
                    ids = self._model.generate(
                        **inputs,
                        **_generation_kwargs(max_new_tokens),
                    )
        except Exception:
            if debug_enabled():
                dlog("VLM generate: model.generate() raised")
                traceback.print_exc()
            raise
        trimmed = ids[0][len(inputs.input_ids[0]):]
        return self._processor.decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False,
        ).strip()

    def _normalize_bbox(self, image: Image.Image, bbox: BBox) -> BBox:
        """Normalize from Qwen's patch-grid coordinates to pixel coordinates."""
        w, h = image.size
        processed = self._processor.image_processor(image)
        _, h_patches, w_patches = processed["image_grid_thw"][0]
        iw, ih = int(w_patches) * 14, int(h_patches) * 14
        x1, y1, x2, y2 = bbox
        return (int(x1 / iw * w), int(y1 / ih * h), int(x2 / iw * w), int(y2 / ih * h))

    def _image_part(self, image: Image.Image) -> dict:
        # qwen_vl_utils resizes each image to its own max_pixels before the processor sees it.
        part: dict = {"type": "image", "image": image}
        if self.max_pixels is not None:
            part["max_pixels"] = self.max_pixels
        return part

    def answer(self, image: str | Image.Image, question: str, system: str, max_new_tokens: int) -> str:
        """Greedy direct answer to a question about one image (no tools)."""
        img = Image.open(image) if isinstance(image, str) else image
        return self._generate(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": [self._image_part(img), {"type": "text", "text": question}]},
            ],
            max_new_tokens=max_new_tokens,
        )

    def detect_roi(
        self,
        image: str | Image.Image,
        prompt: str,
        extra_images: list[str | Image.Image] | None = None,
    ) -> ROIResult:
        img = Image.open(image) if isinstance(image, str) else image

        content: list[dict] = [self._image_part(img)]
        if extra_images:
            for ei in extra_images:
                ei_img = Image.open(ei) if isinstance(ei, str) else ei
                content.append(self._image_part(ei_img))
        content.append({"type": "text", "text": GROUNDING_TEXT.format(prompt=prompt)})

        messages = [
            {"role": "system", "content": GROUNDING_SYSTEM},
            {"role": "user", "content": content},
        ]

        self._attention_save_ctx = None
        if self._attention_run_dir is not None:
            self._roi_call_seq += 1
            call_dir = self._attention_run_dir / f"roi_call_{self._roi_call_seq:03d}"
            self._attention_save_ctx = {
                "call_dir": call_dir,
                "prompt": prompt,
                "image_hw": img.size,
            }

        try:
            raw = self._generate(messages)
        except Exception:
            if debug_enabled():
                dlog(
                    f"detect_roi: _generate failed prompt={prompt!r} "
                    f"image_is_path={isinstance(image, str)} img_size={getattr(img, 'size', None)}"
                )
                traceback.print_exc()
            raise
        finally:
            self._attention_save_ctx = None

        print(f"[VLM:local] raw={raw}")
        if debug_enabled():
            tail = raw if len(raw) <= 1200 else raw[:1200] + "…"
            dlog(f"detect_roi: raw decode ({len(raw)} chars): {tail!r}")

        try:
            parsed = parse_bounding_box_json(raw)
        except Exception:
            if debug_enabled():
                dlog("detect_roi: parse_bounding_box_json failed")
                traceback.print_exc()
            raise
        raw_box: list[int] = parsed[0]["bbox_2d"]
        label: str = parsed[0].get("label", "")
        raw_bbox: BBox = (raw_box[0], raw_box[1], raw_box[2], raw_box[3])
        bbox = (
            self._normalize_bbox(img, raw_bbox)
            if self.bbox_convention == "qwen25_absolute"
            else box_to_pixels(img, raw_bbox, self.bbox_convention)
        )
        print(f"[VLM:local] bbox={bbox} label={label}")
        if debug_enabled():
            dlog(f"detect_roi: ok bbox={bbox} label={label!r}")

        return ROIResult(crop=crop_roi(img, bbox), bbox=bbox, label=label)
