import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from aidan_vision.benchmarks.conditions import get_condition
from aidan_vision.benchmarks.probe_matrix import build_probe_matrix
from aidan_vision.benchmarks import probe_run as probe_run_mod
from aidan_vision.benchmarks.probe_run import (
    EXPECTED_CONDITIONS,
    EXPECTED_IMAGE_INVENTORY_HASH,
    EXPECTED_LOCK_HASHES,
    ExecutionDependencies,
    LocalModelConfig,
    LockExpectations,
    LockValidationError,
    ProbeExecutor,
    atomic_write_json,
    check_smoke_gate,
    collect_provenance,
    condition_config,
    load_locked_probe,
    main,
    select_locked_runs,
)
from aidan_vision.model_lock import AGENT_REVISION, DETECTOR_REVISION
from aidan_vision.request_audit import RequestAuditWriter


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory_hash(rows: list[dict]) -> str:
    inventory = hashlib.sha256()
    for row in rows:
        image_hash = sha256_file(Path(row["image_path"]))
        inventory.update(str(row["sample_id"]).encode("utf-8"))
        inventory.update(b"\0")
        inventory.update(image_hash.encode("ascii"))
        inventory.update(b"\n")
    return inventory.hexdigest()


class ProbeLockTests(unittest.TestCase):
    def setUp(self):
        self._temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self._temporary.cleanup)
        self.lock_dir = Path(self._temporary.name) / "lock"
        image_dir = self.lock_dir / "images"
        image_dir.mkdir(parents=True)
        first = image_dir / "first.png"
        second = image_dir / "second.png"
        Image.new("RGB", (4, 4), "red").save(first)
        Image.new("RGB", (4, 4), "blue").save(second)
        self.rows = [
            {
                "sample_id": "vstar:0",
                "dataset": "vstar",
                "image_path": str(first),
                "question": "Choose A.",
                "answers": ["A"],
                "answer_label": "A",
            },
            {
                "sample_id": "cv-bench:0",
                "dataset": "cv-bench",
                "image_path": str(second),
                "question": "Choose B.",
                "answers": ["B"],
                "answer_label": "B",
            },
        ]
        self.matrix = build_probe_matrix(self.rows, list(EXPECTED_CONDITIONS))
        self._write_lock_files()
        self.expectations = self._current_expectations()
        self.probe = load_locked_probe(self.lock_dir, self.expectations)

    def _write_lock_files(self):
        (self.lock_dir / "manifest_resolved.json").write_text(
            json.dumps(self.rows, indent=2)
        )
        (self.lock_dir / "run_matrix.json").write_text(
            json.dumps(self.matrix, indent=2)
        )
        (self.lock_dir / "compute_estimate.json").write_text(
            json.dumps(self.matrix["estimate"], indent=2)
        )

    def _current_expectations(self):
        names = (
            "manifest_resolved.json",
            "run_matrix.json",
            "compute_estimate.json",
        )
        return LockExpectations(
            lock_hashes={name: sha256_file(self.lock_dir / name) for name in names},
            image_inventory_hash=inventory_hash(self.rows),
            sample_count=2,
            run_count=8,
            answer_turn_cap=22,
            detector_call_cap=14,
            conditions=EXPECTED_CONDITIONS,
        )

    def test_production_lock_hash_constants_are_frozen(self):
        self.assertEqual(
            EXPECTED_LOCK_HASHES["manifest_resolved.json"],
            "d318af05ba66153988071e2b1102a4146e946c20c7858296315da0eec0d17515",
        )
        self.assertEqual(
            EXPECTED_IMAGE_INVENTORY_HASH,
            "4ffcba2b5a870e36578a3a0410d78cf4771873424553c66756bd5a8cb07f0c2b",
        )

    def test_selection_preserves_matrix_order(self):
        selected = select_locked_runs(
            self.probe.runs,
            conditions={"direct", "single_roi_crop_only"},
            sample_ids={"vstar:0"},
            limit=None,
        )
        self.assertEqual(
            [run["condition"] for run in selected],
            ["direct", "single_roi_crop_only"],
        )

    def test_condition_mapping_enforces_registered_turn_caps(self):
        base = LocalModelConfig(
            agent_model="gemma-4-31b-it",
            agent_base_url="http://127.0.0.1:1234/v1",
            agent_api_key="local",
            vlm_model="Qwen/Qwen2.5-VL-7B-Instruct",
            vlm_revision="cc594898137f460bfe9f0759e9844b3ce807cfb5",
        )
        direct = condition_config(
            get_condition("direct"),
            base,
            request_tag="direct-1",
        )
        single = condition_config(
            get_condition("single_roi_crop_only"),
            base,
            request_tag="single-1",
        )
        iterative = condition_config(
            get_condition("iterative_roi_crop_only"),
            base,
            request_tag="iter-1",
        )
        self.assertEqual(
            (direct.max_turns, single.max_turns, iterative.max_turns),
            (1, 2, 4),
        )
        self.assertEqual(
            (direct.max_roi_calls, single.max_roi_calls, iterative.max_roi_calls),
            (0, 1, 3),
        )

    def test_changing_lock_file_byte_is_rejected(self):
        path = self.lock_dir / "run_matrix.json"
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaisesRegex(LockValidationError, "hash"):
            load_locked_probe(self.lock_dir, self.expectations)

    def test_changing_image_byte_is_rejected(self):
        path = Path(self.rows[0]["image_path"])
        path.write_bytes(path.read_bytes() + b"x")
        with self.assertRaisesRegex(LockValidationError, "image inventory"):
            load_locked_probe(self.lock_dir, self.expectations)

    def test_matrix_override_must_match_condition_registry(self):
        self.matrix["runs"][0]["config_overrides"]["baseline"] = False
        self._write_lock_files()
        expectations = self._current_expectations()
        with self.assertRaisesRegex(LockValidationError, "config_overrides"):
            load_locked_probe(self.lock_dir, expectations)

    def test_atomic_json_has_trailing_newline_and_no_temporary_file(self):
        destination = self.lock_dir / "atomic.json"
        atomic_write_json(destination, {"value": 1})
        self.assertTrue(destination.read_text().endswith("\n"))
        self.assertFalse(destination.with_suffix(".json.tmp").exists())

    def test_provenance_resolves_exact_pinned_commits(self):
        resolver_calls = []

        def resolver(**kwargs):
            resolver_calls.append(kwargs)
            return f"/cache/snapshots/{kwargs['revision']}"

        provenance = collect_provenance(
            ["aidan-vision-probe", "--dry-run"],
            command_runner=lambda *args, **kwargs: SimpleNamespace(stdout="gpu\n"),
            snapshot_resolver=resolver,
        )
        self.assertEqual(
            [call["revision"] for call in resolver_calls],
            [AGENT_REVISION, DETECTOR_REVISION],
        )
        self.assertTrue(all(call["local_files_only"] for call in resolver_calls))
        self.assertEqual(
            provenance["models"]["agent"]["requested_revision"],
            AGENT_REVISION,
        )
        self.assertEqual(
            provenance["models"]["detector"]["requested_revision"],
            DETECTOR_REVISION,
        )


class FakeDetector:
    def __init__(self):
        self.identity = "detector-identity"
        self.release_count = 0
        self.delegate_calls = 0
        self.raise_on_call = False

    def detect_roi(self, *args, **kwargs):
        self.delegate_calls += 1
        if self.raise_on_call:
            raise RuntimeError("detector failed")
        return SimpleNamespace()

    def release(self):
        self.release_count += 1


class FakeDetectorFactory:
    def __init__(self):
        self.load_count = 0
        self.detector = FakeDetector()

    def __call__(self, *args, **kwargs):
        self.load_count += 1
        return self.detector


class FakeRunFn:
    def __init__(self, audit_root: Path):
        self.writer = RequestAuditWriter(audit_root)
        self.request_id = 0
        self.call_count = 0
        self.received_detector_ids = []
        self.tool_calls_by_condition = {
            "direct": 0,
            "single_roi_crop_only": 1,
            "iterative_roi_crop_only": 1,
            "iterative_roi_full_tool": 1,
        }
        self.followup_audit_limit_by_condition = {}
        self.failures_remaining = {}
        self.tool_error_conditions = set()
        self.prediction = "A"
        self.parallel_tool_calls = False

    def _write_audit(self, run_tag: str, messages: list[dict]):
        self.request_id += 1
        self.writer.write(
            self.request_id,
            run_tag,
            {
                "model": "gemma-4-31b-it",
                "messages": messages,
                "parallel_tool_calls": self.parallel_tool_calls,
            },
        )

    def __call__(
        self,
        image_path,
        question,
        *,
        config,
        vlm,
        run_dir,
        ground_truth,
    ):
        self.call_count += 1
        condition = config.request_tag.split("::")[-2]
        detector_identity = None
        if vlm is not None:
            detector_identity = vlm.delegate.identity
        self.received_detector_ids.append(detector_identity)

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,YWJj"},
                    }
                ],
            }
        ]
        self._write_audit(config.request_tag, messages)

        remaining = self.failures_remaining.get(condition, 0)
        if remaining:
            self.failures_remaining[condition] = remaining - 1
            raise RuntimeError(f"forced failure for {condition}")

        tool_count = self.tool_calls_by_condition[condition]
        turns = []
        for index in range(tool_count):
            if vlm is None:
                raise RuntimeError("missing detector")
            vlm.detect_roi(image_path, f"region {index}")
            messages.extend(
                [
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "type": "function",
                                "function": {
                                    "name": (
                                        "extract_roi_single_pass"
                                        if config.single_pass
                                        else "extract_roi"
                                    ),
                                    "arguments": "{}",
                                },
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "content": [
                            {
                                "type": "text",
                                "text": "ROI image returned.",
                            }
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": "data:image/png;base64,YWJj"
                                },
                            }
                        ],
                    },
                ]
            )
            followup_limit = self.followup_audit_limit_by_condition.get(
                condition,
                tool_count,
            )
            if index < followup_limit:
                self._write_audit(config.request_tag, messages)
            turns.extend(
                [
                    {"type": "tool_call", "name": "extract_roi", "args": {}},
                    {"type": "tool_output", "text": "ROI image returned."},
                ]
            )
        if condition in self.tool_error_conditions:
            turns.append({"type": "tool_output", "tool_error": "tool failed"})
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "run.json").write_text(
            json.dumps(
                {
                    "answer": self.prediction,
                    "question": question,
                    "ground_truth": ground_truth,
                    "turns": turns,
                }
            )
        )
        return self.prediction


class ProbeExecutorTests(unittest.TestCase):
    def setUp(self):
        self._temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self._temporary.cleanup)
        root = Path(self._temporary.name)
        self.lock_dir = root / "lock"
        self.lock_dir.mkdir()
        image = self.lock_dir / "image.png"
        Image.new("RGB", (4, 4), "green").save(image)
        self.rows = [
            {
                "sample_id": "vstar:0",
                "dataset": "vstar",
                "image_path": str(image),
                "question": "Choose A.",
                "answers": ["A"],
                "answer_label": "A",
                "category": "direct_attributes",
            }
        ]
        matrix = build_probe_matrix(self.rows, list(EXPECTED_CONDITIONS))
        files = {
            "manifest_resolved.json": self.rows,
            "run_matrix.json": matrix,
            "compute_estimate.json": matrix["estimate"],
        }
        for name, value in files.items():
            (self.lock_dir / name).write_text(json.dumps(value, indent=2))
        expectations = LockExpectations(
            lock_hashes={
                name: sha256_file(self.lock_dir / name) for name in files
            },
            image_inventory_hash=inventory_hash(self.rows),
            sample_count=1,
            run_count=4,
            answer_turn_cap=11,
            detector_call_cap=7,
            conditions=EXPECTED_CONDITIONS,
        )
        self.probe = load_locked_probe(self.lock_dir, expectations)
        self.run_root = root / "run"
        self.audit_root = self.run_root / "request_audit"
        self.factory = FakeDetectorFactory()
        self.run_fn = FakeRunFn(self.audit_root)

    def executor(self):
        return ProbeExecutor(
            locked_probe=self.probe,
            run_root=self.run_root,
            audit_root=self.audit_root,
            model_config=LocalModelConfig(),
            dependencies=ExecutionDependencies(
                run_fn=self.run_fn,
                detector_factory=self.factory,
            ),
        )

    def locked_run(self, condition):
        return next(
            run for run in self.probe.runs if run["condition"] == condition
        )

    def artifact(self, run_id, name):
        for status_path in (self.run_root / "runs").glob("*/status.json"):
            status = json.loads(status_path.read_text())
            if status["run_id"] == run_id:
                attempt_dir = self.run_root / status["attempt_dir"]
                return status, attempt_dir / name
        self.fail(f"no status for {run_id}")

    def test_detector_is_loaded_once_reused_and_released(self):
        runs = [
            self.locked_run("direct"),
            self.locked_run("single_roi_crop_only"),
            self.locked_run("iterative_roi_crop_only"),
        ]
        self.executor().execute(runs)
        self.assertEqual(self.factory.load_count, 1)
        self.assertEqual(self.factory.detector.release_count, 1)
        self.assertEqual(
            self.run_fn.received_detector_ids,
            [None, self.factory.detector.identity, self.factory.detector.identity],
        )
        status, _ = self.artifact(runs[-1]["run_id"], "result.json")
        self.assertEqual(status["state"], "success")
        self.assertEqual(status["attempt"], 1)

    def test_successful_status_is_skipped_on_resume(self):
        run = self.locked_run("direct")
        self.executor().execute([run])
        summary = self.executor().execute([run])
        self.assertEqual(self.run_fn.call_count, 1)
        self.assertEqual(summary["skipped"], 1)

    def test_orphaned_attempt_blocks_automatic_reexecution(self):
        run = self.locked_run("direct")
        self.executor().execute([run])
        status_path = next((self.run_root / "runs").glob("*/status.json"))
        status_path.unlink()
        with self.assertRaisesRegex(RuntimeError, "orphaned attempt"):
            self.executor().execute([run])
        attempts = list(status_path.parent.glob("attempt_*"))
        self.assertEqual([path.name for path in attempts], ["attempt_001"])

    def test_error_status_requires_explicit_retry_and_preserves_attempt(self):
        run = self.locked_run("direct")
        self.run_fn.failures_remaining["direct"] = 1
        with self.assertRaisesRegex(RuntimeError, "forced failure"):
            self.executor().execute([run])
        status, first_error = self.artifact(run["run_id"], "error.json")
        self.assertEqual(status["state"], "error")
        first_bytes = first_error.read_bytes()
        with self.assertRaisesRegex(RuntimeError, "retry_errors"):
            self.executor().execute([run])
        self.executor().execute([run], retry_errors=True)
        status, second_result = self.artifact(run["run_id"], "result.json")
        self.assertEqual(status["attempt"], 2)
        self.assertTrue(second_result.is_file())
        self.assertEqual(first_error.read_bytes(), first_bytes)

    def test_three_consecutive_errors_stop_continue_on_error(self):
        for condition in (
            "direct",
            "single_roi_crop_only",
            "iterative_roi_crop_only",
        ):
            self.run_fn.failures_remaining[condition] = 1
        summary = self.executor().execute(
            self.probe.runs,
            continue_on_error=True,
        )
        self.assertEqual(self.run_fn.call_count, 3)
        self.assertEqual(summary["failed"], 3)
        self.assertEqual(summary["stopped_after_consecutive_errors"], 3)

    def test_direct_and_single_enforce_exact_counts(self):
        runs = [
            self.locked_run("direct"),
            self.locked_run("single_roi_crop_only"),
        ]
        self.executor().execute(runs)
        _, direct_path = self.artifact(runs[0]["run_id"], "result.json")
        _, single_path = self.artifact(runs[1]["run_id"], "result.json")
        direct = json.loads(direct_path.read_text())
        single = json.loads(single_path.read_text())
        self.assertEqual(
            (direct["answer_turns_observed"], direct["tool_calls_observed"]),
            (1, 0),
        )
        self.assertEqual(
            (single["answer_turns_observed"], single["tool_calls_observed"]),
            (2, 1),
        )

    def test_executor_rejects_request_without_serial_tool_policy(self):
        run = self.locked_run("direct")
        self.run_fn.parallel_tool_calls = True
        with self.assertRaisesRegex(RuntimeError, "parallel_tool_calls"):
            self.executor().execute([run])
        status, _ = self.artifact(run["run_id"], "error.json")
        self.assertEqual(status["state"], "error")

    def test_iterative_rejects_calls_over_registered_caps(self):
        run = self.locked_run("iterative_roi_crop_only")
        self.run_fn.tool_calls_by_condition["iterative_roi_crop_only"] = 4
        with self.assertRaisesRegex(RuntimeError, "cap"):
            self.executor().execute([run])
        status, _ = self.artifact(run["run_id"], "error.json")
        self.assertEqual(status["state"], "error")

    def test_iterative_rejects_nonsequential_tool_call_accounting(self):
        run = self.locked_run("iterative_roi_crop_only")
        self.run_fn.tool_calls_by_condition["iterative_roi_crop_only"] = 2
        self.run_fn.followup_audit_limit_by_condition[
            "iterative_roi_crop_only"
        ] = 1
        with self.assertRaisesRegex(RuntimeError, "sequential"):
            self.executor().execute([run])
        status, _ = self.artifact(run["run_id"], "error.json")
        self.assertEqual(status["state"], "error")

    def test_failed_detector_call_is_counted(self):
        run = self.locked_run("single_roi_crop_only")
        self.factory.detector.raise_on_call = True
        with self.assertRaisesRegex(RuntimeError, "detector failed"):
            self.executor().execute([run])
        _, error_path = self.artifact(run["run_id"], "error.json")
        error = json.loads(error_path.read_text())
        self.assertEqual(error["detector_calls_attempted"], 1)

    def test_tool_error_rejects_parseable_final_answer(self):
        run = self.locked_run("single_roi_crop_only")
        self.run_fn.tool_error_conditions.add("single_roi_crop_only")
        with self.assertRaisesRegex(RuntimeError, "tool_error"):
            self.executor().execute([run])
        status, _ = self.artifact(run["run_id"], "error.json")
        self.assertEqual(status["state"], "error")

    def test_smoke_gate_ignores_correctness_but_checks_artifacts(self):
        self.run_fn.prediction = "B"
        runs = [
            self.locked_run("direct"),
            self.locked_run("single_roi_crop_only"),
        ]
        self.executor().execute(runs)
        gate = check_smoke_gate(self.run_root)
        self.assertTrue(gate["passed"])
        _, direct_path = self.artifact(runs[0]["run_id"], "result.json")
        direct = json.loads(direct_path.read_text())
        direct["parse_ok"] = False
        atomic_write_json(direct_path, direct)
        malformed = check_smoke_gate(self.run_root)
        self.assertFalse(malformed["passed"])

    def test_smoke_gate_rejects_crop_only_leakage(self):
        runs = [
            self.locked_run("direct"),
            self.locked_run("single_roi_crop_only"),
        ]
        self.executor().execute(runs)
        _, single_path = self.artifact(runs[1]["run_id"], "result.json")
        single = json.loads(single_path.read_text())
        audit_dir = Path(single["audit_root"])
        records = sorted(audit_dir.glob("*/request_*.json"))
        last = records[-1]
        payload = json.loads(last.read_text())
        payload["payload"]["messages"][1]["tool_calls"][0]["function"][
            "arguments"
        ] = '{"prompt":"leaked"}'
        atomic_write_json(last, payload)
        gate = check_smoke_gate(self.run_root)
        self.assertFalse(gate["passed"])
        self.assertTrue(any("arguments" in error for error in gate["errors"]))

    def test_smoke_gate_rechecks_serial_tool_policy(self):
        runs = [
            self.locked_run("direct"),
            self.locked_run("single_roi_crop_only"),
        ]
        self.executor().execute(runs)
        record_path = sorted(self.audit_root.glob("*/request_*.json"))[0]
        record = json.loads(record_path.read_text())
        record["payload"]["parallel_tool_calls"] = True
        atomic_write_json(record_path, record)

        gate = check_smoke_gate(self.run_root)
        self.assertFalse(gate["passed"])
        self.assertTrue(
            any("parallel_tool_calls" in error for error in gate["errors"])
        )


class ProbeCliTests(unittest.TestCase):
    def setUp(self):
        self._temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self._temporary.cleanup)
        root = Path(self._temporary.name)
        self.lock_dir = root / "lock"
        self.lock_dir.mkdir()
        image = self.lock_dir / "image.png"
        Image.new("RGB", (4, 4), "yellow").save(image)
        self.rows = [
            {
                "sample_id": "vstar:0",
                "dataset": "vstar",
                "image_path": str(image),
                "question": "Choose A.",
                "answers": ["A"],
                "answer_label": "A",
            }
        ]
        matrix = build_probe_matrix(self.rows, list(EXPECTED_CONDITIONS))
        values = {
            "manifest_resolved.json": self.rows,
            "run_matrix.json": matrix,
            "compute_estimate.json": matrix["estimate"],
        }
        for name, value in values.items():
            (self.lock_dir / name).write_text(json.dumps(value, indent=2))
        expectations = LockExpectations(
            lock_hashes={
                name: sha256_file(self.lock_dir / name) for name in values
            },
            image_inventory_hash=inventory_hash(self.rows),
            sample_count=1,
            run_count=4,
            answer_turn_cap=11,
            detector_call_cap=7,
            conditions=EXPECTED_CONDITIONS,
        )
        original_expectations = probe_run_mod.PRODUCTION_EXPECTATIONS
        original_provenance = probe_run_mod.collect_provenance
        probe_run_mod.PRODUCTION_EXPECTATIONS = expectations
        probe_run_mod.collect_provenance = lambda argv: {
            "created_at": "test",
            "argv": list(argv),
            "models": {"locked": True},
        }
        self.addCleanup(
            setattr,
            probe_run_mod,
            "PRODUCTION_EXPECTATIONS",
            original_expectations,
        )
        self.addCleanup(
            setattr,
            probe_run_mod,
            "collect_provenance",
            original_provenance,
        )
        self.output = root / "output"

    @staticmethod
    def fail_if_called(*args, **kwargs):
        raise AssertionError("model dependency must not be called")

    def test_dry_run_writes_lock_and_never_calls_models(self):
        result = main(
            [
                "--lock-dir",
                str(self.lock_dir),
                "--output-dir",
                str(self.output),
                "--condition",
                "direct",
                "--condition",
                "single_roi_crop_only",
                "--dry-run",
            ],
            run_fn=self.fail_if_called,
            detector_factory=self.fail_if_called,
        )
        self.assertEqual(result, 0)
        self.assertTrue((self.output / "run_header.json").is_file())
        self.assertTrue(
            (self.output / "locked_inputs" / "manifest_resolved.json").is_file()
        )
        self.assertFalse((self.output / "runs").exists())
        header = json.loads((self.output / "run_header.json").read_text())
        self.assertEqual(header["dry_run"], True)
        self.assertEqual(header["selected_run_count"], 2)
        self.assertEqual(
            len(header["implementation_hashes"]["benchmarks/probe_run.py"]),
            64,
        )

    def test_smoke_selects_only_fixed_two_runs(self):
        run_fn = FakeRunFn(self.output / "request_audit")
        factory = FakeDetectorFactory()
        result = main(
            [
                "--lock-dir",
                str(self.lock_dir),
                "--output-dir",
                str(self.output),
                "--smoke",
            ],
            run_fn=run_fn,
            detector_factory=factory,
        )
        self.assertEqual(result, 0)
        self.assertEqual(run_fn.call_count, 2)
        header = json.loads((self.output / "run_header.json").read_text())
        self.assertEqual(
            header["selected_run_ids"],
            [
                "vstar:0::direct",
                "vstar:0::single_roi_crop_only",
            ],
        )
        gate = json.loads((self.output / "smoke_gate.json").read_text())
        self.assertTrue(gate["passed"])
        self.assertEqual(
            gate["implementation_hashes"],
            header["implementation_hashes"],
        )

    def test_full_execution_refuses_without_passing_smoke_gate(self):
        with self.assertRaisesRegex(SystemExit, "smoke_gate"):
            main(
                [
                    "--lock-dir",
                    str(self.lock_dir),
                    "--output-dir",
                    str(self.output),
                ],
                run_fn=self.fail_if_called,
                detector_factory=self.fail_if_called,
            )

    def test_full_execution_rejects_smoke_from_different_code(self):
        self.output.mkdir()
        atomic_write_json(
            self.output / "smoke_gate.json",
            {
                "schema": "aidan_vision.smoke_gate.v1",
                "passed": True,
                "implementation_hashes": {"benchmarks/probe_run.py": "stale"},
            },
        )
        with self.assertRaisesRegex(SystemExit, "current implementation"):
            main(
                [
                    "--lock-dir",
                    str(self.lock_dir),
                    "--output-dir",
                    str(self.output),
                ],
                run_fn=self.fail_if_called,
                detector_factory=self.fail_if_called,
            )
