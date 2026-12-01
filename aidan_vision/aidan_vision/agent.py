"""ROI Reasoning Agent: builds and runs the agent with a VLM-backed extract_roi tool."""

from __future__ import annotations

import io
import base64
import traceback
from contextlib import contextmanager
from typing import Literal
from pathlib import Path

from PIL import Image
from openai import AsyncOpenAI
from agents import (
    Agent, Runner, RunConfig, function_tool,
    ToolOutputText, ToolOutputImage, ModelSettings,
)
from agents.run_config import CallModelData, ModelInputData
from agents.items import TResponseInputItem
from agents.models.openai_provider import OpenAIProvider

from .config import OASConfig, public_config_dict
from .roi import encode_image_b64
from .roi_tool_output import build_roi_tool_payload
from .vlm import VLM, create_vlm
from ._debug import dlog, debug_enabled
from .run_log import save_run

# Chat Completions default strips non-text tool results; local OpenAI-compatible servers
# (LM Studio, vLLM, etc.) usually accept images in tool messages like LiteLLM/Anthropic.
from agents.models.chatcmpl_converter import Converter as _ChatCmplConverter

_ITEMS_TO_MESSAGES_FN = _ChatCmplConverter.items_to_messages.__func__
RUN_TAG_HEADER = "X-Aidan-Run-Tag"


@classmethod
def _items_to_messages_with_tool_images(
    cls,
    items,
    model=None,
    preserve_thinking_blocks=False,
    preserve_tool_output_all_content=False,
    base_url=None,
    should_replay_reasoning_content=None,
):
    return _ITEMS_TO_MESSAGES_FN(
        cls,
        items,
        model=model,
        preserve_thinking_blocks=preserve_thinking_blocks,
        preserve_tool_output_all_content=True,
        base_url=base_url,
        should_replay_reasoning_content=should_replay_reasoning_content,
    )


@contextmanager
def _preserve_multimodal_tool_messages_for_custom_base_url(enabled: bool):
    if not enabled:
        yield
        return
    # Must keep the class dict descriptor (classmethod), not ``Converter.items_to_messages``
    # (that resolves to a bound method and breaks restore).
    prev = _ChatCmplConverter.__dict__["items_to_messages"]
    _ChatCmplConverter.items_to_messages = _items_to_messages_with_tool_images
    try:
        yield
    finally:
        _ChatCmplConverter.items_to_messages = prev


# Final user message must be answer-only (no labels, markdown, or filler) so metrics
# (e.g. ANLS) and downstream parsers see the exact string, not prose.

_SYSTEM_TOOL_BODY = (
    "Use the extract_roi tool when you need a closer look at part of the image. "
    "Source: 'base' — search the full image; 'roi' — zoom further inside the last crop; "
    "'both' — use the full image with the last crop as extra context when locating a region. "
    "After each tool result, interpret what you see briefly (for yourself), then continue or finish."
)

_ANSWER_ONLY = (
    "When you respond to the user (after tools or without them), output only the answer itself. "
    "Rules for that final message: plain text only — no markdown, no bold, no bullets, no labels "
    "such as 'Answer:', 'The result is...', or 'The [answer] is...'. "
    "Do not wrap the answer in a sentence; do not add a leading or trailing explanation. "
    "Prefer the shortest correct form: a lone number, date, name, span of text, or yes/no as appropriate. "
    "Match wording and casing from the document when you read text from it; otherwise use natural, compact wording. "
    "If the question asks for one fact, reply with that fact alone (no period at the end unless it is part of the answer)."
)

SYSTEM_PROMPT = (
    "You are a visual reasoning assistant for image-based questions. You are being benchmarked. "
    + _SYSTEM_TOOL_BODY
    + " "
    + _ANSWER_ONLY
)

SINGLE_PASS_PROMPT = (
    "You are a visual reasoning assistant for image-based questions. "
    "Use extract_roi exactly once on the single most informative region, then answer. "
    + _ANSWER_ONLY
)

BASELINE_PROMPT = (
    "You are a visual reasoning assistant for image-based questions. "
    "Reason from the image without tools. "
    + _ANSWER_ONLY
)

def _openai_client_kwargs(config: OASConfig) -> dict:
    kwargs = {
        "api_key": config.agent_api_key,
        "base_url": config.agent_base_url,
        "max_retries": config.agent_max_retries,
        "timeout": config.agent_timeout_seconds,
    }
    if config.request_tag:
        kwargs["default_headers"] = {RUN_TAG_HEADER: config.request_tag}
    return kwargs


def _model_settings(config: OASConfig) -> ModelSettings:
    return ModelSettings(
        reasoning=config.reasoning,
        max_tokens=config.agent_max_tokens,
        parallel_tool_calls=False,
    )


def _make_provider(config: OASConfig) -> OpenAIProvider | None:
    """Build a custom OpenAI provider when non-default base_url or api_key is set."""
    if config.agent_base_url is None and config.agent_api_key is None:
        return None
    client = AsyncOpenAI(**_openai_client_kwargs(config))
    return OpenAIProvider(openai_client=client, use_responses=False)


def _roi_context_filter(
    data: CallModelData,
    *,
    redact_roi_tool_arguments: bool = False,
) -> ModelInputData:
    """Strip ROI images from all prior tool outputs; inject only the latest as a user message.

    The filter modifies what is *sent* to the model (not stored in all_items),
    so injected user messages are automatically ephemeral.
    """
    items = list(data.model_data.input)
    new_items = list(items)

    if redact_roi_tool_arguments:
        for i, item in enumerate(new_items):
            if not isinstance(item, dict):
                continue
            if item.get("type") != "function_call":
                continue
            if item.get("name") not in {"extract_roi", "extract_roi_single_pass"}:
                continue
            redacted = dict(item)
            redacted["arguments"] = "{}"
            new_items[i] = redacted

    fco_with_images: list[tuple[int, list]] = []
    for i, item in enumerate(new_items):
        if isinstance(item, dict) and item.get("type") == "function_call_output":
            output = item.get("output", "")
            if isinstance(output, list):
                imgs = [o for o in output if isinstance(o, dict) and o.get("type") == "input_image"]
                if imgs:
                    fco_with_images.append((i, imgs))

    if not fco_with_images:
        if redact_roi_tool_arguments:
            return ModelInputData(input=new_items, instructions=data.model_data.instructions)
        return data.model_data

    for idx, _ in fco_with_images:
        item = dict(new_items[idx])
        output = item["output"]
        if isinstance(output, list):
            text_parts = [o for o in output if not (isinstance(o, dict) and o.get("type") == "input_image")]
            item["output"] = text_parts if text_parts else "[image removed]"
        new_items[idx] = item

    last_idx, last_images = fco_with_images[-1]
    new_items.insert(last_idx + 1, {"role": "user", "content": last_images})

    return ModelInputData(input=new_items, instructions=data.model_data.instructions)


def run_oas(
    image_path: str,
    question: str,
    config: OASConfig | None = None,
    vlm: VLM | None = None,
    run_dir: Path | None = None,
    ground_truth: str = "",
) -> str:
    """Run the ROI reasoning agent on a single image + question.

    Args:
        image_path: Path to the input image.
        question: The question to answer about the image.
        config: Inference configuration. Uses defaults if None.
        vlm: Pre-initialized VLM instance. Created from config if None.
        run_dir: Directory to save structured run logs. Skipped if None.
        ground_truth: Ground truth answer for evaluation logging.

    Returns:
        The agent's final text answer.
    """
    config = config or OASConfig()
    needs_vlm = not config.baseline and config.roi_output_mode != "prompt_only"
    attn_run_dir: Path | None = None
    if needs_vlm and run_dir is not None and config.capture_vlm_attention and config.vlm_backend == "local":
        attn_run_dir = Path(run_dir) / "vlm_attention"
        attn_run_dir.mkdir(parents=True, exist_ok=True)

    vlm_owned = needs_vlm and vlm is None
    if needs_vlm:
        vlm = vlm or create_vlm(
            config.vlm_backend,
            config.vlm_model,
            revision=config.vlm_revision,
            local_files_only=config.vlm_local_files_only,
            attention_run_dir=attn_run_dir,
            attention_layers=config.vlm_attention_layers,
        )

    roi_state: dict[str, Image.Image | None] = {"last": None}
    roi_call_state: dict[str, int] = {"count": 0}

    def _check_roi_call_limit() -> None:
        if config.max_roi_calls is not None and roi_call_state["count"] >= config.max_roi_calls:
            raise RuntimeError(f"ROI call cap exceeded: max_roi_calls={config.max_roi_calls}")
        roi_call_state["count"] += 1

    def _roi_tool_parts(prompt: str, source: str, result) -> list:
        payload = build_roi_tool_payload(
            prompt=prompt,
            source=source,
            bbox=result.bbox,
            label=result.label,
            mode=config.roi_output_mode,
        )
        parts: list = []
        if payload.text:
            parts.append(ToolOutputText(text=payload.text))
        if payload.include_image:
            buf = io.BytesIO()
            result.crop.save(buf, format="PNG")
            data_url = f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}"
            parts.append(ToolOutputImage(image_url=data_url))
        return parts

    def _prompt_only_tool_parts(prompt: str) -> list:
        payload = build_roi_tool_payload(
            prompt=prompt,
            source="base",
            bbox=(0, 0, 0, 0),
            label="",
            mode="prompt_only",
        )
        return [ToolOutputText(text=payload.text)]

    @function_tool
    def extract_roi(prompt: str, source: Literal["base", "roi", "both"] = "base") -> list:
        """Extract a zoomed-in region of interest from the image.

        Args:
            prompt: Describe the specific region to extract.
            source: Which image(s) to search within.
                "base" — original full image (default).
                "roi"  — previous extracted region only; use to zoom further into the last crop.
                "both" — original image with last ROI as additional context; crops from the original.
        """
        last = roi_state["last"]
        if source == "roi" and last is not None:
            primary, extra = last, None
        elif source == "both" and last is not None:
            primary, extra = image_path, [last]
        else:
            primary, extra = image_path, None

        if debug_enabled():
            dlog(f"extract_roi call: source={source!r} prompt={prompt!r} extra_n={len(extra) if extra else 0}")
        try:
            if config.roi_output_mode == "prompt_only":
                _check_roi_call_limit()
                return _prompt_only_tool_parts(prompt)
            if vlm is None:
                raise RuntimeError("ROI VLM is unavailable for this run")
            _check_roi_call_limit()
            result = vlm.detect_roi(primary, prompt, extra)
        except Exception as e:
            if debug_enabled():
                dlog(f"extract_roi FAILED: {type(e).__name__}: {e}")
                traceback.print_exc()
            raise
        if debug_enabled():
            dlog(f"extract_roi OK: bbox={result.bbox} label={result.label!r}")
        roi_state["last"] = result.crop

        return _roi_tool_parts(prompt, source, result)

    @function_tool
    def extract_roi_single_pass(prompt: str) -> list:
        """Extract a zoomed-in region of interest from the image.

        Args:
            prompt: Describe the specific region to extract.
        """
        primary, extra = image_path, None

        if debug_enabled():
            dlog(f"extract_roi_single_pass: prompt={prompt!r}")
        try:
            if config.roi_output_mode == "prompt_only":
                _check_roi_call_limit()
                return _prompt_only_tool_parts(prompt)
            if vlm is None:
                raise RuntimeError("ROI VLM is unavailable for this run")
            _check_roi_call_limit()
            result = vlm.detect_roi(primary, prompt, extra)
        except Exception as e:
            if debug_enabled():
                dlog(f"extract_roi_single_pass FAILED: {type(e).__name__}: {e}")
                traceback.print_exc()
            raise
        if debug_enabled():
            dlog(f"extract_roi_single_pass OK: bbox={result.bbox}")
        roi_state["last"] = result.crop

        return _roi_tool_parts(prompt, "base", result)

    p = SYSTEM_PROMPT
    if config.agent_base_url:
        reasoning_overlay = """

            Reasoning policy (internal): scale effort to difficulty — light for obvious extraction,
            deeper only for ambiguity, many constraints, or error-prone judgment. Do not overthink
            simple read-off questions. Use reasoning to decide tool use, not to delay a clear answer.

            Final reply (user-visible): still only the bare answer — same rules as above: no markdown,
            no preamble or labels, shortest correct string. Internal reasoning must not leak into filler
            in the final message.
        """
        p += reasoning_overlay

    if config.baseline:
        agent = Agent(
            name="ROI Reasoning Agent",
            instructions=BASELINE_PROMPT,
            model=config.agent_model,
            model_settings=_model_settings(config),
        )
    elif config.single_pass:
        agent = Agent(
            name="ROI Reasoning Agent",
            instructions=SINGLE_PASS_PROMPT,
            tools=[extract_roi_single_pass],
            model=config.agent_model,
            model_settings=_model_settings(config),
        )
    else:
        agent = Agent(
            name="ROI Reasoning Agent",
            instructions=p,
            tools=[extract_roi],
            model=config.agent_model,
            model_settings=_model_settings(config),
        )

    initial_input: list[TResponseInputItem] = [{
        "role": "user",
        "content": [
            {"type": "input_text", "text": question},
            {"type": "input_image", "image_url": f"data:image/png;base64,{encode_image_b64(image_path)}"},
        ],
    }]

    provider = _make_provider(config)
    redact_roi_tool_arguments = config.roi_output_mode in {"crop_only", "label_only", "bbox_only"}
    run_config = RunConfig(
        call_model_input_filter=lambda data: _roi_context_filter(
            data,
            redact_roi_tool_arguments=redact_roi_tool_arguments,
        ),
        tracing_disabled=True,
        **({"model_provider": provider} if provider else {}),
    )

    try:
        with _preserve_multimodal_tool_messages_for_custom_base_url(
            bool(config.agent_base_url),
        ):
            result = Runner.run_sync(
                agent, initial_input, max_turns=config.max_turns, run_config=run_config,
            )

        if config.single_pass and not config.baseline and roi_call_state["count"] != 1:
            raise RuntimeError(
                f"single_pass requires exactly one ROI tool call; observed {roi_call_state['count']}"
            )

        if run_dir is not None:
            cfg_dict = public_config_dict(config)
            if debug_enabled():
                cfg_dict = {**cfg_dict, "debug": True}
            extra_run_fields: dict | None = None
            pending: dict = {}
            if attn_run_dir is not None:
                pending["vlm_attention"] = {
                    "directory": "vlm_attention",
                    "layers": config.vlm_attention_layers,
                }
            if config.agent_base_url:
                pending["llm_attention"] = {
                    "available": False,
                    "reason": (
                        "The agent calls an OpenAI-compatible HTTP server (e.g. gemma_server.py with "
                        "ExLlamaV3). That stack does not expose attention weights in API responses; "
                        "instrument the server or use a HuggingFace generate() path to log LLM attentions."
                    ),
                }
            if pending:
                extra_run_fields = pending
            save_run(
                run_dir,
                image_path,
                question,
                ground_truth,
                result,
                config_dict=cfg_dict,
                extra_run_fields=extra_run_fields,
            )

        return result.final_output
    finally:
        if vlm_owned and vlm is not None and hasattr(vlm, "release"):
            vlm.release()
