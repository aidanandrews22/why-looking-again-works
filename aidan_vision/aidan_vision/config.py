"""Configuration for OAS inference runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

from .model_lock import AGENT_MAX_TOKENS, AGENT_TIMEOUT_SECONDS
from .roi_tool_output import RoiOutputMode


@dataclass
class OASConfig:
    """All configuration for a single OAS inference run.

    Agent model: the LLM that reasons and decides when to call tools.
        - "gpt-5.4"  (default, uses OpenAI API)
        - Any model ID served behind an OpenAI-compatible endpoint
          (set agent_base_url / agent_api_key accordingly).

    VLM: the vision-language model used for bounding-box detection inside
    the extract_roi tool.
        - "openrouter" → calls OpenRouter API  (default)
        - "local"      → runs a Qwen VL model locally via HF transformers
          (vlm_model HuggingFace id, e.g. Qwen/Qwen2.5-VL-7B-Instruct,
          Qwen/Qwen3-VL-8B-Instruct-FP8, Qwen/Qwen3-VL-8B-Thinking-FP8)
    """

    # --- agent (reasoning) model ---
    agent_model: str = "gpt-5.4"
    agent_base_url: str | None = None
    agent_api_key: str | None = None
    agent_max_retries: int = 0
    agent_timeout_seconds: float = AGENT_TIMEOUT_SECONDS
    agent_max_tokens: int = AGENT_MAX_TOKENS
    request_tag: str | None = None

    # --- VLM for bounding-box detection ---
    vlm_backend: Literal["openrouter", "local"] = "openrouter"
    vlm_model: str = ""  # empty → backend-specific default
    vlm_revision: str | None = None
    vlm_local_files_only: bool = False

    # --- inference settings ---
    max_turns: int = 50
    reasoning: dict = field(default_factory=lambda: {"effort": "medium", "summary": "auto"})

    baseline: bool = False
    single_pass: bool = False

    # Controls what the ROI tool returns to the answer model.
    # "full" preserves historical behavior and is leakage-prone.
    roi_output_mode: RoiOutputMode = "full"
    # None preserves historical behavior. Probe conditions should set 1 or 3.
    max_roi_calls: int | None = None

    # When True and vlm_backend is local, each detect_roi forward saves attention tensors
    # under run_dir/vlm_attention/ (see meta.json in each roi_call_* folder).
    capture_vlm_attention: bool = False
    # Comma-separated 0-based layer indices, or "-1" for the last layer only (saves VRAM).
    vlm_attention_layers: str = "-1"


def public_config_dict(config: OASConfig) -> dict:
    """Return a serializable configuration with secrets removed."""
    data = asdict(config)
    if data.get("agent_api_key"):
        data["agent_api_key"] = "<redacted>"
    return data
