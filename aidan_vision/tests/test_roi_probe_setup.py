import argparse
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from aidan_vision import agent as agent_mod
from aidan_vision.benchmarks.conditions import (
    estimate_condition_calls,
    get_condition,
    implemented_conditions,
)
from aidan_vision.benchmarks.docvqa_run import _build_config
from aidan_vision.benchmarks.probe_matrix import build_probe_matrix, write_probe_matrix
from aidan_vision.benchmarks.vision_probe_manifest import (
    answer_letter,
    choice_text,
    cvbench_manifest_row,
    sample_cvbench_examples_per_task,
    sample_cvbench_examples_total,
    vstar_manifest_row,
)
from aidan_vision.config import OASConfig
from aidan_vision.roi_tool_output import build_roi_tool_payload


class RoiToolOutputModeTests(unittest.TestCase):
    def test_crop_only_payload_contains_image_without_detector_metadata(self):
        payload = build_roi_tool_payload(
            prompt="zoom the diseased leaf",
            source="base",
            bbox=(10, 20, 30, 40),
            label="brown lesion",
            mode="crop_only",
        )
        self.assertTrue(payload.include_image)
        self.assertEqual(payload.text, "ROI image returned.")
        self.assertNotIn("brown lesion", payload.text)
        self.assertNotIn("10", payload.text)
        self.assertNotIn("zoom the diseased leaf", payload.text)

    def test_full_payload_preserves_historical_metadata(self):
        payload = build_roi_tool_payload(
            prompt="zoom the clock",
            source="roi",
            bbox=(1, 2, 3, 4),
            label="clock face",
            mode="full",
        )
        self.assertTrue(payload.include_image)
        self.assertEqual(
            payload.text,
            "ROI extracted for 'zoom the clock'. Source: roi. Bbox: (1, 2, 3, 4). Label: clock face.",
        )

    def test_text_only_ablation_modes_exclude_image(self):
        cases = {
            "label_only": "Detector label: clock face.",
            "bbox_only": "Detector bbox: (1, 2, 3, 4).",
            "prompt_only": "ROI request: zoom the clock.",
        }
        for mode, expected in cases.items():
            with self.subTest(mode=mode):
                payload = build_roi_tool_payload(
                    prompt="zoom the clock",
                    source="base",
                    bbox=(1, 2, 3, 4),
                    label="clock face",
                    mode=mode,
                )
                self.assertFalse(payload.include_image)
                self.assertEqual(payload.text, expected)


class ConditionRegistryTests(unittest.TestCase):
    def test_primary_probe_conditions_are_implemented(self):
        names = {c.name for c in implemented_conditions()}
        self.assertIn("direct", names)
        self.assertIn("single_roi_crop_only", names)
        self.assertIn("iterative_roi_crop_only", names)
        self.assertIn("iterative_roi_full_tool", names)

    def test_crop_only_condition_sets_leakage_control_fields(self):
        spec = get_condition("iterative_roi_crop_only")
        self.assertFalse(spec.baseline)
        self.assertFalse(spec.single_pass)
        self.assertEqual(spec.roi_output_mode, "crop_only")
        self.assertEqual(spec.max_roi_calls, 3)
        self.assertTrue(spec.runnable)

    def test_compute_estimate_counts_answer_and_roi_caps(self):
        estimate = estimate_condition_calls(
            sample_count=10,
            names=["direct", "single_roi_crop_only", "iterative_roi_crop_only"],
        )
        self.assertEqual(estimate["sample_count"], 10)
        self.assertEqual(estimate["answer_model_calls"], 70)
        self.assertEqual(estimate["answer_model_call_cap"], 70)
        self.assertEqual(estimate["answer_run_count"], 30)
        self.assertEqual(estimate["roi_tool_call_cap"], 40)
        self.assertEqual(estimate["roi_detector_call_cap"], 40)
        self.assertEqual(estimate["conditions"], ["direct", "single_roi_crop_only", "iterative_roi_crop_only"])

    def test_prompt_only_has_no_detector_call_cap(self):
        estimate = estimate_condition_calls(sample_count=10, names=["prompt_only_control"])
        self.assertEqual(estimate["answer_model_calls"], 40)
        self.assertEqual(estimate["roi_tool_call_cap"], 30)
        self.assertEqual(estimate["roi_detector_call_cap"], 0)


class ProbeMatrixTests(unittest.TestCase):
    def test_build_probe_matrix_expands_rows_by_condition(self):
        rows = [
            {
                "sample_id": "vstar:0",
                "dataset": "vstar",
                "image_path": "/tmp/a.png",
                "question": "What color is the tiny object?",
                "answers": ["red"],
            }
        ]
        matrix = build_probe_matrix(rows, ["direct", "iterative_roi_crop_only"])
        self.assertEqual(len(matrix["runs"]), 2)
        self.assertEqual(matrix["runs"][0]["condition"], "direct")
        self.assertEqual(matrix["runs"][1]["condition"], "iterative_roi_crop_only")
        self.assertEqual(matrix["estimate"]["answer_model_calls"], 5)
        self.assertEqual(matrix["estimate"]["roi_detector_call_cap"], 3)

    def test_write_probe_matrix_persists_json_files(self):
        rows = [
            {
                "sample_id": "cvbench:0",
                "dataset": "cv-bench",
                "image_path": "/tmp/b.png",
                "question": "Which object is closer?",
                "answers": ["A"],
            }
        ]
        with tempfile.TemporaryDirectory() as td:
            out = write_probe_matrix(
                out_dir=Path(td),
                rows=rows,
                condition_names=["direct"],
                provenance={"source": "unit-test"},
            )
            self.assertTrue((out / "manifest_resolved.json").is_file())
            self.assertTrue((out / "run_matrix.json").is_file())
            self.assertTrue((out / "compute_estimate.json").is_file())
            estimate = json.loads((out / "compute_estimate.json").read_text())
            self.assertEqual(estimate["sample_count"], 1)
            self.assertEqual(estimate["answer_model_calls"], 1)


class VisionProbeManifestTests(unittest.TestCase):
    def test_answer_letter_and_choice_text(self):
        self.assertEqual(answer_letter("(C)"), "C")
        self.assertEqual(answer_letter("b"), "B")
        self.assertEqual(choice_text("(B)", ["red", "blue", "green"]), "blue")
        self.assertIsNone(choice_text("(D)", ["red", "blue", "green"]))

    def test_vstar_manifest_row_normalizes_fields(self):
        with tempfile.TemporaryDirectory() as td:
            image_path = Path(td) / "sample.jpg"
            image_path.write_bytes(b"fake")
            row = vstar_manifest_row(
                {
                    "image": "direct_attributes/sample.jpg",
                    "text": "What material?\n(A) rubber\n(B) cotton",
                    "category": "direct_attributes",
                    "question_id": "7",
                    "label": "a",
                },
                row_index=7,
                image_path=image_path,
            )
        self.assertEqual(row["sample_id"], "vstar:7")
        self.assertEqual(row["dataset"], "vstar")
        self.assertEqual(row["answers"], ["A"])
        self.assertEqual(row["source_image"], "direct_attributes/sample.jpg")

    def test_cvbench_manifest_row_includes_label_and_choice_text(self):
        with tempfile.TemporaryDirectory() as td:
            image_path = Path(td) / "sample.png"
            image_path.write_bytes(b"fake")
            row = cvbench_manifest_row(
                {
                    "idx": 42,
                    "task": "Depth",
                    "type": "3D",
                    "question": "Which is closer?",
                    "prompt": "Which is closer?\n(A) table\n(B) bookcase",
                    "choices": ["table", "bookcase"],
                    "answer": "(B)",
                    "image": Image.new("RGB", (4, 4)),
                    "filename": "img/3D/depth/x.jpg",
                    "bbox": [[1.0, 2.0, 3.0, 4.0]],
                },
                row_index=2,
                config="3D",
                image_path=image_path,
            )
        self.assertEqual(row["sample_id"], "cvbench:3D:42")
        self.assertEqual(row["answers"], ["B", "(B)", "bookcase"])
        self.assertEqual(row["answer_text"], "bookcase")
        self.assertEqual(row["task"], "Depth")

    def test_cvbench_sampling_is_deterministic_and_stratified(self):
        rows_by_config = {
            "2D": [
                {"task": "Count", "idx": i}
                for i in range(4)
            ] + [
                {"task": "Relation", "idx": i}
                for i in range(4, 8)
            ],
            "3D": [
                {"task": "Depth", "idx": i}
                for i in range(8, 12)
            ] + [
                {"task": "Distance", "idx": i}
                for i in range(12, 16)
            ],
        }
        first = sample_cvbench_examples_per_task(rows_by_config, per_task=2, seed=11)
        second = sample_cvbench_examples_per_task(rows_by_config, per_task=2, seed=11)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 8)
        counts = {}
        for config, _, row in first:
            counts[(config, row["task"])] = counts.get((config, row["task"]), 0) + 1
        self.assertEqual(set(counts.values()), {2})

    def test_cvbench_total_sampling_balances_remainder_across_strata(self):
        rows_by_config = {
            "2D": [
                {"task": "Count", "idx": i}
                for i in range(10)
            ] + [
                {"task": "Relation", "idx": i}
                for i in range(10, 20)
            ],
            "3D": [
                {"task": "Depth", "idx": i}
                for i in range(20, 30)
            ] + [
                {"task": "Distance", "idx": i}
                for i in range(30, 40)
            ],
        }
        selected = sample_cvbench_examples_total(rows_by_config, total=30, seed=11)
        self.assertEqual(len(selected), 30)
        counts = {}
        for config, _, row in selected:
            counts[(config, row["task"])] = counts.get((config, row["task"]), 0) + 1
        self.assertEqual(sorted(counts.values()), [7, 7, 8, 8])


class DocVqaConfigTests(unittest.TestCase):
    def test_build_config_records_roi_output_mode_and_call_cap(self):
        ns = argparse.Namespace(
            single_pass=False,
            max_turns=50,
            agent_model="gpt-5.4",
            agent_base_url=None,
            agent_api_key=None,
            vlm_backend="openrouter",
            vlm_model="",
            baseline=False,
            roi_output_mode="crop_only",
            max_roi_calls=3,
        )
        config = _build_config(ns)
        self.assertEqual(config.roi_output_mode, "crop_only")
        self.assertEqual(config.max_roi_calls, 3)

    def test_single_pass_defaults_to_one_roi_call_cap(self):
        ns = argparse.Namespace(
            single_pass=True,
            max_turns=50,
            agent_model="gpt-5.4",
            agent_base_url=None,
            agent_api_key=None,
            vlm_backend="openrouter",
            vlm_model="",
            baseline=False,
            roi_output_mode="crop_only",
            max_roi_calls=None,
        )
        config = _build_config(ns)
        self.assertEqual(config.max_turns, 3)
        self.assertEqual(config.max_roi_calls, 1)


class RoiContextFilterTests(unittest.TestCase):
    def test_crop_only_redacts_roi_tool_arguments_before_next_model_call(self):
        items = [
            {
                "type": "function_call",
                "name": "extract_roi",
                "arguments": '{"prompt":"zoom the diseased leaf","source":"base"}',
                "call_id": "call_1",
            },
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": [
                    {"type": "input_text", "text": "ROI image returned."},
                    {"type": "input_image", "image_url": "data:image/png;base64,abc"},
                ],
            },
        ]
        data = SimpleNamespace(model_data=agent_mod.ModelInputData(input=items, instructions="instructions"))

        filtered = agent_mod._roi_context_filter(data, redact_roi_tool_arguments=True)

        self.assertEqual(filtered.input[0]["arguments"], "{}")
        self.assertEqual(filtered.input[1]["output"], [{"type": "input_text", "text": "ROI image returned."}])
        self.assertEqual(filtered.input[2], {
            "role": "user",
            "content": [{"type": "input_image", "image_url": "data:image/png;base64,abc"}],
        })


class BaselineRuntimeTests(unittest.TestCase):
    def test_baseline_run_does_not_initialize_vlm(self):
        class FakeResult:
            final_output = "red"
            new_items = []

        def fail_create_vlm(*args, **kwargs):
            raise AssertionError("baseline run should not initialize a VLM")

        def fake_run_sync(*args, **kwargs):
            return FakeResult()

        original_create_vlm = agent_mod.create_vlm
        original_run_sync = agent_mod.Runner.run_sync
        agent_mod.create_vlm = fail_create_vlm
        agent_mod.Runner.run_sync = staticmethod(fake_run_sync)
        try:
            with tempfile.TemporaryDirectory() as td:
                image_path = Path(td) / "image.png"
                Image.new("RGB", (8, 8), (255, 0, 0)).save(image_path)
                answer = agent_mod.run_oas(
                    str(image_path),
                    "What color is the square?",
                    config=OASConfig(baseline=True),
                )
        finally:
            agent_mod.create_vlm = original_create_vlm
            agent_mod.Runner.run_sync = original_run_sync

        self.assertEqual(answer, "red")

    def test_prompt_only_run_does_not_initialize_vlm(self):
        class FakeResult:
            final_output = "red"
            new_items = []

        def fail_create_vlm(*args, **kwargs):
            raise AssertionError("prompt-only control should not initialize a VLM")

        def fake_run_sync(*args, **kwargs):
            return FakeResult()

        original_create_vlm = agent_mod.create_vlm
        original_run_sync = agent_mod.Runner.run_sync
        agent_mod.create_vlm = fail_create_vlm
        agent_mod.Runner.run_sync = staticmethod(fake_run_sync)
        try:
            with tempfile.TemporaryDirectory() as td:
                image_path = Path(td) / "image.png"
                Image.new("RGB", (8, 8), (255, 0, 0)).save(image_path)
                answer = agent_mod.run_oas(
                    str(image_path),
                    "What color is the square?",
                    config=OASConfig(roi_output_mode="prompt_only", max_roi_calls=3),
                )
        finally:
            agent_mod.create_vlm = original_create_vlm
            agent_mod.Runner.run_sync = original_run_sync

        self.assertEqual(answer, "red")

    def test_single_pass_fails_when_model_skips_roi_call(self):
        class FakeVLM:
            def detect_roi(self, *args, **kwargs):
                raise AssertionError("fake runner should not call tools")

        class FakeResult:
            final_output = "red"
            new_items = []

        def fake_run_sync(*args, **kwargs):
            return FakeResult()

        original_run_sync = agent_mod.Runner.run_sync
        agent_mod.Runner.run_sync = staticmethod(fake_run_sync)
        try:
            with tempfile.TemporaryDirectory() as td:
                image_path = Path(td) / "image.png"
                Image.new("RGB", (8, 8), (255, 0, 0)).save(image_path)
                with self.assertRaisesRegex(RuntimeError, "single_pass requires exactly one ROI tool call"):
                    agent_mod.run_oas(
                        str(image_path),
                        "What color is the square?",
                        config=OASConfig(single_pass=True, max_roi_calls=1),
                        vlm=FakeVLM(),
                    )
        finally:
            agent_mod.Runner.run_sync = original_run_sync
