"""Pre-registered benchmark condition registry and dry compute estimates."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

from ..roi_tool_output import RoiOutputMode


@dataclass(frozen=True)
class ConditionSpec:
    name: str
    description: str
    baseline: bool
    single_pass: bool
    roi_output_mode: RoiOutputMode
    max_roi_calls: int | None
    answer_repeats: int
    runnable: bool
    reason_not_runnable: str = ""

    @property
    def roi_tool_call_cap_per_sample(self) -> int:
        if self.baseline:
            return 0
        return self.max_roi_calls if self.max_roi_calls is not None else 0

    @property
    def roi_detector_call_cap_per_sample(self) -> int:
        if self.roi_output_mode == "prompt_only":
            return 0
        return self.roi_tool_call_cap_per_sample

    @property
    def answer_model_call_cap_per_sample(self) -> int:
        return self.answer_repeats * (1 + self.roi_tool_call_cap_per_sample)

    def to_dict(self) -> dict:
        return asdict(self)


CONDITIONS: dict[str, ConditionSpec] = {
    "direct": ConditionSpec(
        name="direct",
        description="No-tool direct image baseline.",
        baseline=True,
        single_pass=False,
        roi_output_mode="full",
        max_roi_calls=0,
        answer_repeats=1,
        runnable=True,
    ),
    "single_roi_crop_only": ConditionSpec(
        name="single_roi_crop_only",
        description=(
            "Exactly one ROI tool call; model starts from the full image, then receives one crop image "
            "plus generic tool text."
        ),
        baseline=False,
        single_pass=True,
        roi_output_mode="crop_only",
        max_roi_calls=1,
        answer_repeats=1,
        runnable=True,
    ),
    "iterative_roi_crop_only": ConditionSpec(
        name="iterative_roi_crop_only",
        description=(
            "Agent may call ROI up to three times; model starts from the full image, and later turns "
            "receive only the latest ROI crop image plus generic tool text."
        ),
        baseline=False,
        single_pass=False,
        roi_output_mode="crop_only",
        max_roi_calls=3,
        answer_repeats=1,
        runnable=True,
    ),
    "iterative_roi_full_tool": ConditionSpec(
        name="iterative_roi_full_tool",
        description="Historical full tool output: crop image plus prompt echo, source, bbox, and detector label.",
        baseline=False,
        single_pass=False,
        roi_output_mode="full",
        max_roi_calls=3,
        answer_repeats=1,
        runnable=True,
    ),
    "label_only_control": ConditionSpec(
        name="label_only_control",
        description="Detector label text only; no crop image.",
        baseline=False,
        single_pass=False,
        roi_output_mode="label_only",
        max_roi_calls=3,
        answer_repeats=1,
        runnable=True,
    ),
    "bbox_only_control": ConditionSpec(
        name="bbox_only_control",
        description="Detector bbox text only; no crop image.",
        baseline=False,
        single_pass=False,
        roi_output_mode="bbox_only",
        max_roi_calls=3,
        answer_repeats=1,
        runnable=True,
    ),
    "prompt_only_control": ConditionSpec(
        name="prompt_only_control",
        description="Agent ROI request text echoed back; no detector call, detector evidence, or crop image.",
        baseline=False,
        single_pass=False,
        roi_output_mode="prompt_only",
        max_roi_calls=3,
        answer_repeats=1,
        runnable=True,
    ),
    "direct_self_consistency_3": ConditionSpec(
        name="direct_self_consistency_3",
        description="Three independent direct no-tool answers with plurality/majority aggregation.",
        baseline=True,
        single_pass=False,
        roi_output_mode="full",
        max_roi_calls=0,
        answer_repeats=3,
        runnable=False,
        reason_not_runnable="Requires aggregation harness; not implemented in the current runner.",
    ),
    "fixed_tiling": ConditionSpec(
        name="fixed_tiling",
        description="Deterministic grid crops supplied without detector labels.",
        baseline=False,
        single_pass=False,
        roi_output_mode="crop_only",
        max_roi_calls=0,
        answer_repeats=1,
        runnable=False,
        reason_not_runnable="Requires tiling input harness; not implemented in the current runner.",
    ),
}


def get_condition(name: str) -> ConditionSpec:
    try:
        return CONDITIONS[name]
    except KeyError as e:
        raise KeyError(f"Unknown condition {name!r}. Available: {sorted(CONDITIONS)}") from e


def implemented_conditions() -> list[ConditionSpec]:
    return [spec for spec in CONDITIONS.values() if spec.runnable]


def estimate_condition_calls(sample_count: int, names: Iterable[str]) -> dict:
    specs = [get_condition(name) for name in names]
    return {
        "sample_count": sample_count,
        "conditions": [spec.name for spec in specs],
        "answer_model_calls": sum(sample_count * spec.answer_model_call_cap_per_sample for spec in specs),
        "answer_model_call_cap": sum(sample_count * spec.answer_model_call_cap_per_sample for spec in specs),
        "answer_run_count": sum(sample_count * spec.answer_repeats for spec in specs),
        "roi_tool_call_cap": sum(sample_count * spec.roi_tool_call_cap_per_sample for spec in specs),
        "roi_detector_call_cap": sum(sample_count * spec.roi_detector_call_cap_per_sample for spec in specs),
        "not_runnable": [
            {"name": spec.name, "reason": spec.reason_not_runnable}
            for spec in specs
            if not spec.runnable
        ],
    }
