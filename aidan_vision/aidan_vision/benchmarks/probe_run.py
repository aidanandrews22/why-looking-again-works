"""Auditable execution of the locked V*Bench/CV-Bench ROI probe."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Callable, Sequence

from ..agent import run_oas
from ..config import OASConfig, public_config_dict
from ..model_lock import (
    AGENT_BASE_URL,
    AGENT_MAX_TOKENS,
    AGENT_MODEL_NAME,
    AGENT_REPOSITORY,
    AGENT_REVISION,
    AGENT_TIMEOUT_SECONDS,
    DETECTOR_MAX_NEW_TOKENS,
    DETECTOR_REPOSITORY,
    DETECTOR_REVISION,
)
from ..vlm import create_vlm
from .conditions import ConditionSpec, get_condition
from .probe_analysis import analyze_complete_probe, summarize_results
from .probe_score import score_option
from ..request_audit import (
    check_crop_only_audit,
    check_serial_tool_policy,
    load_audit_records,
)

EXPECTED_LOCK_HASHES = {
    "manifest_resolved.json": (
        "d318af05ba66153988071e2b1102a4146e946c20c7858296315da0eec0d17515"
    ),
    "run_matrix.json": (
        "0306fd84f4c00bddb45121886cbec36cbc36d6ed23f2702b62c5512a8dd96fee"
    ),
    "compute_estimate.json": (
        "b83848a6f03bfde44d779ee75469315adf55c395ca800c649863ac726ebda37a"
    ),
}
EXPECTED_IMAGE_INVENTORY_HASH = (
    "4ffcba2b5a870e36578a3a0410d78cf4771873424553c66756bd5a8cb07f0c2b"
)
EXPECTED_CONDITIONS = (
    "direct",
    "single_roi_crop_only",
    "iterative_roi_crop_only",
    "iterative_roi_full_tool",
)


class LockValidationError(ValueError):
    """Raised before execution when the dry lock no longer matches its contract."""


@dataclass(frozen=True)
class LockExpectations:
    lock_hashes: dict[str, str]
    image_inventory_hash: str
    sample_count: int
    run_count: int
    answer_turn_cap: int
    detector_call_cap: int
    conditions: tuple[str, ...]


@dataclass(frozen=True)
class LockedProbe:
    lock_dir: Path
    rows: list[dict]
    runs: list[dict]
    estimate: dict
    lock_hashes: dict[str, str]
    image_hashes: dict[str, str]
    image_inventory_hash: str


PRODUCTION_EXPECTATIONS = LockExpectations(
    lock_hashes=EXPECTED_LOCK_HASHES,
    image_inventory_hash=EXPECTED_IMAGE_INVENTORY_HASH,
    sample_count=60,
    run_count=240,
    answer_turn_cap=660,
    detector_call_cap=420,
    conditions=EXPECTED_CONDITIONS,
)


@dataclass(frozen=True)
class LocalModelConfig:
    agent_model: str = AGENT_MODEL_NAME
    agent_base_url: str = AGENT_BASE_URL
    agent_api_key: str = "local"
    vlm_model: str = DETECTOR_REPOSITORY
    vlm_revision: str = DETECTOR_REVISION
    vlm_local_files_only: bool = True


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_implementation_hashes() -> dict[str, str]:
    package_root = Path(__file__).resolve().parents[1]
    files = {
        "__init__.py": package_root / "__init__.py",
        "benchmarks/probe_run.py": Path(__file__).resolve(),
        "benchmarks/probe_score.py": package_root / "benchmarks" / "probe_score.py",
        "benchmarks/probe_analysis.py": package_root
        / "benchmarks"
        / "probe_analysis.py",
        "benchmarks/conditions.py": package_root / "benchmarks" / "conditions.py",
        "agent.py": package_root / "agent.py",
        "config.py": package_root / "config.py",
        "model_lock.py": package_root / "model_lock.py",
        "request_audit.py": package_root / "request_audit.py",
        "roi.py": package_root / "roi.py",
        "roi_tool_output.py": package_root / "roi_tool_output.py",
        "run_log.py": package_root / "run_log.py",
        "server_protocol.py": package_root / "server_protocol.py",
        "vlm/__init__.py": package_root / "vlm" / "__init__.py",
        "vlm/local.py": package_root / "vlm" / "local.py",
        "gemma_server.py": package_root.parent / "gemma_server.py",
    }
    return {name: sha256_file(path) for name, path in files.items()}


def _registered_overrides(spec: ConditionSpec) -> dict:
    return {
        "baseline": spec.baseline,
        "single_pass": spec.single_pass,
        "roi_output_mode": spec.roi_output_mode,
        "max_roi_calls": spec.max_roi_calls,
    }


def _validate_lock_structure(
    rows: list[dict],
    matrix: dict,
    estimate: dict,
    expectations: LockExpectations,
) -> list[dict]:
    runs = matrix.get("runs")
    if not isinstance(runs, list):
        raise LockValidationError("run_matrix.json has no runs list")
    if len(rows) != expectations.sample_count:
        raise LockValidationError(
            f"sample count mismatch: {len(rows)} != {expectations.sample_count}"
        )
    if matrix.get("sample_count") != expectations.sample_count:
        raise LockValidationError("matrix sample_count does not match lock")
    if len(runs) != expectations.run_count:
        raise LockValidationError(
            f"run count mismatch: {len(runs)} != {expectations.run_count}"
        )
    if matrix.get("estimate") != estimate:
        raise LockValidationError("matrix estimate differs from compute_estimate.json")

    estimate_conditions = tuple(estimate.get("conditions", []))
    matrix_conditions = tuple(
        item.get("name") for item in matrix.get("conditions", []) if isinstance(item, dict)
    )
    if estimate_conditions != expectations.conditions:
        raise LockValidationError("compute condition order differs from lock")
    if matrix_conditions != expectations.conditions:
        raise LockValidationError("matrix condition order differs from lock")
    if estimate.get("sample_count") != expectations.sample_count:
        raise LockValidationError("estimate sample_count differs from lock")
    if estimate.get("answer_model_call_cap") != expectations.answer_turn_cap:
        raise LockValidationError("answer-model turn cap differs from lock")
    if estimate.get("roi_detector_call_cap") != expectations.detector_call_cap:
        raise LockValidationError("detector-call cap differs from lock")
    if estimate.get("not_runnable"):
        raise LockValidationError("locked matrix contains non-runnable conditions")

    expected_pairs = [
        (row_index, row.get("sample_id"), condition)
        for row_index, row in enumerate(rows)
        for condition in expectations.conditions
    ]
    if len(expected_pairs) != len(runs):
        raise LockValidationError("sample and condition counts do not expand to run count")

    seen_run_ids: set[str] = set()
    for run, (row_index, sample_id, condition) in zip(runs, expected_pairs):
        if not isinstance(run, dict):
            raise LockValidationError("matrix run is not an object")
        expected_run_id = f"{sample_id}::{condition}"
        if (
            run.get("row_index") != row_index
            or run.get("sample_id") != sample_id
            or run.get("condition") != condition
            or run.get("run_id") != expected_run_id
        ):
            raise LockValidationError("matrix run order or identity differs from lock")
        if run.get("dataset") != rows[row_index].get("dataset"):
            raise LockValidationError(f"dataset mismatch for {expected_run_id}")
        if not run.get("runnable") or run.get("reason_not_runnable"):
            raise LockValidationError(f"locked run is not runnable: {expected_run_id}")
        if expected_run_id in seen_run_ids:
            raise LockValidationError(f"duplicate run_id: {expected_run_id}")
        seen_run_ids.add(expected_run_id)
        expected_overrides = _registered_overrides(get_condition(condition))
        if run.get("config_overrides") != expected_overrides:
            raise LockValidationError(
                f"config_overrides differ from registry for {expected_run_id}"
            )
    return runs


def load_locked_probe(
    lock_dir: Path,
    expectations: LockExpectations = PRODUCTION_EXPECTATIONS,
) -> LockedProbe:
    lock_dir = Path(lock_dir).resolve()
    observed_hashes: dict[str, str] = {}
    for name, expected_hash in expectations.lock_hashes.items():
        path = lock_dir / name
        if not path.is_file():
            raise LockValidationError(f"missing lock file: {path}")
        observed_hash = sha256_file(path)
        observed_hashes[name] = observed_hash
        if observed_hash != expected_hash:
            raise LockValidationError(
                f"lock hash mismatch for {name}: {observed_hash} != {expected_hash}"
            )

    rows = json.loads((lock_dir / "manifest_resolved.json").read_text())
    matrix = json.loads((lock_dir / "run_matrix.json").read_text())
    estimate = json.loads((lock_dir / "compute_estimate.json").read_text())
    if not isinstance(rows, list) or not isinstance(matrix, dict) or not isinstance(estimate, dict):
        raise LockValidationError("lock files have invalid top-level JSON types")
    runs = _validate_lock_structure(rows, matrix, estimate, expectations)

    inventory = hashlib.sha256()
    image_hashes: dict[str, str] = {}
    for row in rows:
        sample_id = str(row.get("sample_id"))
        if sample_id in image_hashes:
            raise LockValidationError(f"duplicate sample_id: {sample_id}")
        image_path = Path(row.get("image_path", ""))
        if not image_path.is_file():
            raise LockValidationError(f"missing locked image for {sample_id}: {image_path}")
        image_hash = sha256_file(image_path)
        image_hashes[sample_id] = image_hash
        inventory.update(sample_id.encode("utf-8"))
        inventory.update(b"\0")
        inventory.update(image_hash.encode("ascii"))
        inventory.update(b"\n")
    observed_inventory = inventory.hexdigest()
    if observed_inventory != expectations.image_inventory_hash:
        raise LockValidationError(
            "image inventory hash mismatch: "
            f"{observed_inventory} != {expectations.image_inventory_hash}"
        )

    return LockedProbe(
        lock_dir=lock_dir,
        rows=rows,
        runs=runs,
        estimate=estimate,
        lock_hashes=observed_hashes,
        image_hashes=image_hashes,
        image_inventory_hash=observed_inventory,
    )


def select_locked_runs(
    runs: list[dict],
    *,
    conditions: set[str] | None = None,
    sample_ids: set[str] | None = None,
    limit: int | None = None,
) -> list[dict]:
    if limit is not None and limit < 0:
        raise ValueError("limit must be non-negative")
    selected = [
        run
        for run in runs
        if (conditions is None or run["condition"] in conditions)
        and (sample_ids is None or run["sample_id"] in sample_ids)
    ]
    return selected if limit is None else selected[:limit]


def condition_config(
    spec: ConditionSpec,
    base: LocalModelConfig,
    *,
    request_tag: str,
) -> OASConfig:
    if not spec.runnable:
        raise ValueError(f"condition is not runnable: {spec.name}")
    return OASConfig(
        agent_model=base.agent_model,
        agent_base_url=base.agent_base_url,
        agent_api_key=base.agent_api_key,
        agent_max_retries=0,
        agent_timeout_seconds=AGENT_TIMEOUT_SECONDS,
        agent_max_tokens=AGENT_MAX_TOKENS,
        request_tag=request_tag,
        vlm_backend="local",
        vlm_model=base.vlm_model,
        vlm_revision=base.vlm_revision,
        vlm_local_files_only=base.vlm_local_files_only,
        max_turns=spec.answer_model_call_cap_per_sample,
        baseline=spec.baseline,
        single_pass=spec.single_pass,
        roi_output_mode=spec.roi_output_mode,
        max_roi_calls=spec.max_roi_calls,
    )


def atomic_write_json(path: Path, value: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def collect_provenance(
    argv: Sequence[str],
    *,
    command_runner: Callable = subprocess.run,
    snapshot_resolver: Callable | None = None,
) -> dict:
    if snapshot_resolver is None:
        from huggingface_hub import snapshot_download

        snapshot_resolver = snapshot_download

    command = command_runner(
        ["nvidia-smi"],
        capture_output=True,
        text=True,
        check=True,
    )
    agent_snapshot = snapshot_resolver(
        repo_id=AGENT_REPOSITORY,
        revision=AGENT_REVISION,
        local_files_only=True,
    )
    detector_snapshot = snapshot_resolver(
        repo_id=DETECTOR_REPOSITORY,
        revision=DETECTOR_REVISION,
        local_files_only=True,
    )
    package_versions: dict[str, str | None] = {}
    for name in (
        "openai",
        "openai-agents",
        "torch",
        "transformers",
        "Pillow",
        "huggingface-hub",
    ):
        try:
            package_versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            package_versions[name] = None

    return {
        "created_at": datetime.now(UTC).isoformat(),
        "argv": list(argv),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": package_versions,
        "nvidia_smi": command.stdout,
        "models": {
            "agent": {
                "id": AGENT_MODEL_NAME,
                "repository": AGENT_REPOSITORY,
                "requested_revision": AGENT_REVISION,
                "resolved_snapshot": Path(agent_snapshot).name,
            },
            "detector": {
                "id": DETECTOR_REPOSITORY,
                "repository": DETECTOR_REPOSITORY,
                "requested_revision": DETECTOR_REVISION,
                "resolved_snapshot": Path(detector_snapshot).name,
            },
        },
    }


@dataclass(frozen=True)
class ExecutionDependencies:
    run_fn: Callable
    detector_factory: Callable
    clock: Callable[[], float] = time.perf_counter


class CountingVLM:
    def __init__(self, delegate) -> None:
        self.delegate = delegate
        self.call_count = 0

    def detect_roi(self, *args, **kwargs):
        self.call_count += 1
        return self.delegate.detect_roi(*args, **kwargs)

    def release(self) -> None:
        if hasattr(self.delegate, "release"):
            self.delegate.release()


def _safe_run_key(run_id: str) -> str:
    prefix = re.sub(r"[^A-Za-z0-9._-]", "_", run_id).strip("._-")
    prefix = (prefix or "run")[:96]
    digest = hashlib.sha256(run_id.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}-{digest}"


def _run_directory(run_root: Path, run_id: str) -> Path:
    return Path(run_root) / "runs" / _safe_run_key(run_id)


def _read_json(path: Path) -> dict:
    value = json.loads(Path(path).read_text())
    if not isinstance(value, dict):
        raise RuntimeError(f"expected JSON object in {path}")
    return value


def _read_status(run_root: Path, run_id: str) -> dict | None:
    path = _run_directory(run_root, run_id) / "status.json"
    return _read_json(path) if path.is_file() else None


def _next_attempt(run_directory: Path) -> int:
    numbers: list[int] = []
    if run_directory.exists():
        for path in run_directory.glob("attempt_[0-9][0-9][0-9]"):
            try:
                numbers.append(int(path.name.removeprefix("attempt_")))
            except ValueError:
                continue
    return max(numbers, default=0) + 1


def _attempt_relative(run_root: Path, attempt_dir: Path) -> str:
    return attempt_dir.relative_to(run_root).as_posix()


def _turn_observations(run_data: dict) -> tuple[int, bool]:
    turns = run_data.get("turns")
    if not isinstance(turns, list):
        raise RuntimeError("run.json has no turns list")
    tool_calls = 0
    tool_error = False
    for turn in turns:
        if not isinstance(turn, dict):
            raise RuntimeError("run.json contains a non-object turn")
        if turn.get("type") == "tool_call":
            tool_calls += 1
        if "tool_error" in turn:
            tool_error = True
    return tool_calls, tool_error


def _validate_observed_counts(
    spec: ConditionSpec,
    *,
    answer_turns: int,
    tool_calls: int,
    detector_calls: int,
) -> None:
    if answer_turns < 1:
        raise RuntimeError("no audited answer-model request was observed")
    if answer_turns > spec.answer_model_call_cap_per_sample:
        raise RuntimeError(
            f"answer-model turn cap exceeded for {spec.name}: "
            f"{answer_turns} > {spec.answer_model_call_cap_per_sample}"
        )
    if tool_calls > spec.roi_tool_call_cap_per_sample:
        raise RuntimeError(
            f"ROI tool-call cap exceeded for {spec.name}: "
            f"{tool_calls} > {spec.roi_tool_call_cap_per_sample}"
        )
    if detector_calls > spec.roi_detector_call_cap_per_sample:
        raise RuntimeError(
            f"detector-call cap exceeded for {spec.name}: "
            f"{detector_calls} > {spec.roi_detector_call_cap_per_sample}"
        )

    if spec.name == "direct":
        if (answer_turns, tool_calls, detector_calls) != (1, 0, 0):
            raise RuntimeError(
                "direct count mismatch: expected answer/tool/detector=(1, 0, 0), "
                f"observed {(answer_turns, tool_calls, detector_calls)}"
            )
    elif spec.name == "single_roi_crop_only":
        if (answer_turns, tool_calls, detector_calls) != (2, 1, 1):
            raise RuntimeError(
                "single ROI count mismatch: expected answer/tool/detector=(2, 1, 1), "
                f"observed {(answer_turns, tool_calls, detector_calls)}"
            )
    elif answer_turns != tool_calls + 1:
        raise RuntimeError(
            f"sequential turn/tool count mismatch for {spec.name}: "
            f"expected answer_turns == tool_calls + 1, observed "
            f"{answer_turns} != {tool_calls} + 1"
        )
    elif detector_calls != tool_calls:
        raise RuntimeError(
            f"detector/tool count mismatch for {spec.name}: "
            f"{detector_calls} != {tool_calls}"
        )


def read_completed_results(
    run_root: Path,
    runs: Sequence[dict] | None = None,
) -> list[dict]:
    run_root = Path(run_root)
    if runs is None:
        statuses = sorted((run_root / "runs").glob("*/status.json"))
        status_values = [_read_json(path) for path in statuses]
    else:
        status_values = [
            status
            for run in runs
            if (status := _read_status(run_root, run["run_id"])) is not None
        ]

    results: list[dict] = []
    for status in status_values:
        if status.get("state") != "success":
            continue
        attempt_dir = run_root / status["attempt_dir"]
        result_path = attempt_dir / "result.json"
        if not result_path.is_file():
            raise RuntimeError(
                f"success status has no result.json: {status.get('run_id')}"
            )
        results.append(_read_json(result_path))
    return results


def _attempted_totals(run_root: Path, runs: Sequence[dict]) -> tuple[int, int]:
    answer_turns = 0
    detector_calls = 0
    for run in runs:
        run_dir = _run_directory(run_root, run["run_id"])
        for attempt_dir in sorted(run_dir.glob("attempt_[0-9][0-9][0-9]")):
            artifact = attempt_dir / "result.json"
            if not artifact.is_file():
                artifact = attempt_dir / "error.json"
            if not artifact.is_file():
                continue
            data = _read_json(artifact)
            answer_turns += int(data.get("answer_turns_observed", 0))
            detector_calls += int(data.get("detector_calls_attempted", 0))
    return answer_turns, detector_calls


class ProbeExecutor:
    def __init__(
        self,
        *,
        locked_probe: LockedProbe,
        run_root: Path,
        audit_root: Path,
        model_config: LocalModelConfig,
        dependencies: ExecutionDependencies,
    ) -> None:
        self.locked_probe = locked_probe
        self.run_root = Path(run_root).resolve()
        self.audit_root = Path(audit_root).resolve()
        self.model_config = model_config
        self.dependencies = dependencies

    def _summary(
        self,
        runs: Sequence[dict],
        *,
        skipped: int,
        stopped_after_consecutive_errors: int | None,
    ) -> dict:
        successful = 0
        failed = 0
        for run in runs:
            status = _read_status(self.run_root, run["run_id"])
            if status is None:
                continue
            if status.get("state") == "success":
                successful += 1
            elif status.get("state") == "error":
                failed += 1
        results = read_completed_results(self.run_root, runs)
        answer_turns, detector_calls = _attempted_totals(self.run_root, runs)
        conditions = sorted({run["condition"] for run in runs})
        summary = {
            "schema": "aidan_vision.probe_summary.v1",
            "updated_at": datetime.now(UTC).isoformat(),
            "selected": len(runs),
            "successful": successful,
            "failed": failed,
            "unattempted": len(runs) - successful - failed,
            "skipped": skipped,
            "attempted_answer_turns": answer_turns,
            "attempted_detector_calls": detector_calls,
            "condition_summaries": {
                condition: summarize_results(
                    [row for row in results if row["condition"] == condition]
                )
                for condition in conditions
            },
            "selected_run_ids": [run["run_id"] for run in runs],
            "stopped_after_consecutive_errors": stopped_after_consecutive_errors,
        }
        atomic_write_json(self.run_root / "summary.json", summary)
        return summary

    def execute(
        self,
        runs: Sequence[dict],
        *,
        retry_errors: bool = False,
        continue_on_error: bool = False,
    ) -> dict:
        selected = list(runs)
        selected_ids = [run["run_id"] for run in selected]
        if len(selected_ids) != len(set(selected_ids)):
            raise ValueError("selected runs contain duplicate run_id values")
        self.run_root.mkdir(parents=True, exist_ok=True)
        self.audit_root.mkdir(parents=True, exist_ok=True)

        detector: CountingVLM | None = None
        skipped = 0
        consecutive_errors = 0
        stopped_after: int | None = None
        try:
            for run in selected:
                prior_status = _read_status(self.run_root, run["run_id"])
                run_dir = _run_directory(self.run_root, run["run_id"])
                if prior_status is not None and prior_status.get("state") == "success":
                    skipped += 1
                    consecutive_errors = 0
                    self._summary(
                        selected,
                        skipped=skipped,
                        stopped_after_consecutive_errors=stopped_after,
                    )
                    continue
                if (
                    prior_status is not None
                    and prior_status.get("state") == "error"
                    and not retry_errors
                ):
                    self._summary(
                        selected,
                        skipped=skipped,
                        stopped_after_consecutive_errors=stopped_after,
                    )
                    raise RuntimeError(
                        f"run {run['run_id']} has an error status; "
                        "set retry_errors=True to allocate a new attempt"
                    )
                if prior_status is None and any(run_dir.glob("attempt_*")):
                    self._summary(
                        selected,
                        skipped=skipped,
                        stopped_after_consecutive_errors=stopped_after,
                    )
                    raise RuntimeError(
                        f"run {run['run_id']} has an orphaned attempt without status; "
                        "inspect and reconcile it before reexecution"
                    )

                attempt_number = _next_attempt(run_dir)
                attempt_name = f"attempt_{attempt_number:03d}"
                attempt_dir = run_dir / attempt_name
                attempt_dir.mkdir(parents=True, exist_ok=False)
                request_tag = f"{run['run_id']}::{attempt_name}"
                spec = get_condition(run["condition"])
                config = condition_config(
                    spec,
                    self.model_config,
                    request_tag=request_tag,
                )
                row = self.locked_probe.rows[run["row_index"]]
                started_at = datetime.now(UTC).isoformat()
                started_clock = self.dependencies.clock()
                atomic_write_json(
                    attempt_dir / "attempt.json",
                    {
                        "schema": "aidan_vision.probe_attempt.v1",
                        "run": run,
                        "source_row": row,
                        "attempt": attempt_number,
                        "request_tag": request_tag,
                        "started_at": started_at,
                        "config": public_config_dict(config),
                    },
                )

                detector_before = detector.call_count if detector is not None else 0
                try:
                    if not spec.baseline and detector is None:
                        delegate = self.dependencies.detector_factory(
                            "local",
                            self.model_config.vlm_model,
                            revision=self.model_config.vlm_revision,
                            local_files_only=self.model_config.vlm_local_files_only,
                        )
                        detector = CountingVLM(delegate)
                        detector_before = 0

                    prediction = self.dependencies.run_fn(
                        row["image_path"],
                        row["question"],
                        config=config,
                        vlm=None if spec.baseline else detector,
                        run_dir=attempt_dir,
                        ground_truth=row["answer_label"],
                    )
                    run_json_path = attempt_dir / "run.json"
                    if not run_json_path.is_file():
                        raise RuntimeError("run function returned without run.json")
                    run_data = _read_json(run_json_path)
                    if str(run_data.get("answer")) != str(prediction):
                        raise RuntimeError("run.json answer differs from returned prediction")
                    tool_calls, has_tool_error = _turn_observations(run_data)
                    if has_tool_error:
                        raise RuntimeError("run.json contains tool_error")

                    audits = load_audit_records(self.audit_root, request_tag)
                    serial_policy_audit = check_serial_tool_policy(audits)
                    if not serial_policy_audit["passed"]:
                        raise RuntimeError("; ".join(serial_policy_audit["errors"]))
                    answer_turns = len(audits)
                    detector_after = detector.call_count if detector is not None else 0
                    detector_calls = detector_after - detector_before
                    _validate_observed_counts(
                        spec,
                        answer_turns=answer_turns,
                        tool_calls=tool_calls,
                        detector_calls=detector_calls,
                    )
                    score = score_option(str(prediction), row["answer_label"])
                    result = {
                        "schema": "aidan_vision.probe_result.v1",
                        "run_id": run["run_id"],
                        "sample_id": run["sample_id"],
                        "dataset": run["dataset"],
                        "condition": run["condition"],
                        "row_index": run["row_index"],
                        "attempt": attempt_number,
                        "request_tag": request_tag,
                        **score.to_dict(),
                        "answer_turns_observed": answer_turns,
                        "tool_calls_observed": tool_calls,
                        "detector_calls_attempted": detector_calls,
                        "elapsed_seconds": self.dependencies.clock() - started_clock,
                        "audit_root": str(self.audit_root),
                        "audit_record_count": answer_turns,
                        "serial_tool_policy_audit": serial_policy_audit,
                        "category": row.get("category"),
                        "task": row.get("task"),
                    }
                    if spec.name == "single_roi_crop_only":
                        result["crop_only_audit"] = check_crop_only_audit(audits)
                    atomic_write_json(attempt_dir / "result.json", result)
                    status = {
                        "schema": "aidan_vision.probe_status.v1",
                        "run_id": run["run_id"],
                        "state": "success",
                        "attempt": attempt_number,
                        "attempt_dir": _attempt_relative(self.run_root, attempt_dir),
                        "updated_at": datetime.now(UTC).isoformat(),
                    }
                    atomic_write_json(run_dir / "status.json", status)
                    consecutive_errors = 0
                except Exception as error:
                    audits = load_audit_records(self.audit_root, request_tag)
                    detector_after = detector.call_count if detector is not None else 0
                    detector_calls = max(0, detector_after - detector_before)
                    tool_calls = 0
                    run_json_path = attempt_dir / "run.json"
                    if run_json_path.is_file():
                        try:
                            tool_calls, _ = _turn_observations(_read_json(run_json_path))
                        except Exception:
                            tool_calls = 0
                    error_data = {
                        "schema": "aidan_vision.probe_error.v1",
                        "run_id": run["run_id"],
                        "sample_id": run["sample_id"],
                        "dataset": run["dataset"],
                        "condition": run["condition"],
                        "attempt": attempt_number,
                        "request_tag": request_tag,
                        "error_type": type(error).__name__,
                        "error_message": str(error),
                        "traceback": traceback.format_exc(),
                        "answer_turns_observed": len(audits),
                        "tool_calls_observed": tool_calls,
                        "detector_calls_attempted": detector_calls,
                        "elapsed_seconds": self.dependencies.clock() - started_clock,
                        "audit_root": str(self.audit_root),
                    }
                    atomic_write_json(attempt_dir / "error.json", error_data)
                    status = {
                        "schema": "aidan_vision.probe_status.v1",
                        "run_id": run["run_id"],
                        "state": "error",
                        "attempt": attempt_number,
                        "attempt_dir": _attempt_relative(self.run_root, attempt_dir),
                        "updated_at": datetime.now(UTC).isoformat(),
                    }
                    atomic_write_json(run_dir / "status.json", status)
                    consecutive_errors += 1
                    if consecutive_errors >= 3 and continue_on_error:
                        stopped_after = consecutive_errors
                    self._summary(
                        selected,
                        skipped=skipped,
                        stopped_after_consecutive_errors=stopped_after,
                    )
                    if not continue_on_error:
                        raise
                    if stopped_after is not None:
                        break

                self._summary(
                    selected,
                    skipped=skipped,
                    stopped_after_consecutive_errors=stopped_after,
                )
        finally:
            if detector is not None:
                detector.release()

        summary = self._summary(
            selected,
            skipped=skipped,
            stopped_after_consecutive_errors=stopped_after,
        )
        completed = read_completed_results(self.run_root, self.locked_probe.runs)
        if (
            len(self.locked_probe.runs) == PRODUCTION_EXPECTATIONS.run_count
            and len(completed) == PRODUCTION_EXPECTATIONS.run_count
        ):
            atomic_write_json(
                self.run_root / "analysis.json",
                analyze_complete_probe(completed),
            )
        return summary


def check_smoke_gate(run_root: Path) -> dict:
    run_root = Path(run_root).resolve()
    sample_id = "vstar:0"
    conditions = ["direct", "single_roi_crop_only"]
    errors: list[str] = []
    results: dict[str, dict] = {}

    for condition in conditions:
        run_id = f"{sample_id}::{condition}"
        status = _read_status(run_root, run_id)
        if status is None:
            errors.append(f"{condition}: missing status")
            continue
        if status.get("state") != "success":
            errors.append(f"{condition}: status is not success")
            continue
        result_path = run_root / status.get("attempt_dir", "") / "result.json"
        if not result_path.is_file():
            errors.append(f"{condition}: missing result.json")
            continue
        try:
            result = _read_json(result_path)
        except Exception as error:
            errors.append(f"{condition}: malformed result.json: {error}")
            continue
        results[condition] = result
        if result.get("run_id") != run_id:
            errors.append(f"{condition}: result run_id mismatch")
        if result.get("parse_ok") is not True or result.get("parsed_label") not in set("ABCDEF"):
            errors.append(f"{condition}: score record is not parseable")
        request_tag = result.get("request_tag")
        audit_root_value = result.get("audit_root")
        if not request_tag or not audit_root_value:
            errors.append(f"{condition}: missing audit location")
            continue
        audits = load_audit_records(Path(audit_root_value), request_tag)
        if not audits:
            errors.append(f"{condition}: missing request audit")
        if len(audits) != result.get("answer_turns_observed"):
            errors.append(f"{condition}: audit count differs from result")
        serial_policy_audit = check_serial_tool_policy(audits)
        errors.extend(
            f"{condition}: {error}"
            for error in serial_policy_audit["errors"]
        )

    direct = results.get("direct")
    if direct is not None and (
        direct.get("answer_turns_observed"),
        direct.get("tool_calls_observed"),
        direct.get("detector_calls_attempted"),
    ) != (1, 0, 0):
        errors.append("direct: expected answer/tool/detector counts (1, 0, 0)")

    single = results.get("single_roi_crop_only")
    if single is not None:
        if (
            single.get("answer_turns_observed"),
            single.get("tool_calls_observed"),
            single.get("detector_calls_attempted"),
        ) != (2, 1, 1):
            errors.append(
                "single_roi_crop_only: expected answer/tool/detector counts (2, 1, 1)"
            )
        request_tag = single.get("request_tag")
        audit_root_value = single.get("audit_root")
        if request_tag and audit_root_value:
            audit_check = check_crop_only_audit(
                load_audit_records(Path(audit_root_value), request_tag)
            )
            errors.extend(
                f"single_roi_crop_only: {error}" for error in audit_check["errors"]
            )

    return {
        "schema": "aidan_vision.smoke_gate.v1",
        "sample_id": sample_id,
        "conditions": conditions,
        "passed": not errors,
        "errors": errors,
        "prediction_correctness_required": False,
        "implementation_hashes": collect_implementation_hashes(),
    }


def _copy_locked_inputs(probe: LockedProbe, run_root: Path) -> None:
    destination = run_root / "locked_inputs"
    destination.mkdir(parents=True, exist_ok=True)
    for name in EXPECTED_LOCK_HASHES:
        shutil.copyfile(probe.lock_dir / name, destination / name)
    atomic_write_json(
        destination / "image_inventory.json",
        {
            "schema": "aidan_vision.image_inventory.v1",
            "image_hashes": probe.image_hashes,
            "image_inventory_hash": probe.image_inventory_hash,
        },
    )


def _runtime_lock_dict(model_config: LocalModelConfig) -> dict:
    public_model_config = asdict(model_config)
    public_model_config["agent_api_key"] = "<redacted>"
    return {
        "model_config": public_model_config,
        "agent_repository": AGENT_REPOSITORY,
        "agent_revision": AGENT_REVISION,
        "agent_max_retries": 0,
        "agent_timeout_seconds": AGENT_TIMEOUT_SECONDS,
        "agent_max_tokens": AGENT_MAX_TOKENS,
        "detector_repository": DETECTOR_REPOSITORY,
        "detector_revision": DETECTOR_REVISION,
        "detector_max_new_tokens": DETECTOR_MAX_NEW_TOKENS,
    }


def main(
    argv: Sequence[str] | None = None,
    *,
    run_fn: Callable = run_oas,
    detector_factory: Callable = create_vlm,
) -> int:
    parser = argparse.ArgumentParser(
        description="Run the locked local-model V*Bench/CV-Bench ROI probe"
    )
    parser.add_argument(
        "--lock-dir",
        type=Path,
        default=Path("output/probe_vstar30_cv30_dry_20260731_v2"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--request-audit-dir", type=Path)
    parser.add_argument("--condition", action="append")
    parser.add_argument("--sample-id", action="append")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    args = parser.parse_args(argv)

    selectors_present = bool(
        args.condition or args.sample_id or args.limit is not None
    )
    if args.smoke and selectors_present:
        parser.error("--smoke is incompatible with --condition, --sample-id, and --limit")
    if not args.dry_run and not args.smoke and selectors_present:
        parser.error("non-dry selected subsets are not permitted; use the fixed --smoke")
    if args.limit is not None and args.limit < 0:
        parser.error("--limit must be non-negative")

    probe = load_locked_probe(args.lock_dir, PRODUCTION_EXPECTATIONS)
    if args.smoke:
        selected = select_locked_runs(
            probe.runs,
            conditions={"direct", "single_roi_crop_only"},
            sample_ids={"vstar:0"},
            limit=None,
        )
    else:
        requested_conditions = set(args.condition) if args.condition else None
        if requested_conditions is not None:
            unknown = requested_conditions - set(PRODUCTION_EXPECTATIONS.conditions)
            if unknown:
                parser.error(f"unknown locked conditions: {sorted(unknown)}")
        requested_samples = set(args.sample_id) if args.sample_id else None
        selected = select_locked_runs(
            probe.runs,
            conditions=requested_conditions,
            sample_ids=requested_samples,
            limit=args.limit,
        )
    if not selected:
        parser.error("selection matched no locked runs")

    run_root = args.output_dir.resolve()
    audit_root = (
        args.request_audit_dir.resolve()
        if args.request_audit_dir is not None
        else run_root / "request_audit"
    )
    model_config = LocalModelConfig()
    implementation_hashes = collect_implementation_hashes()
    run_root.mkdir(parents=True, exist_ok=True)
    _copy_locked_inputs(probe, run_root)

    cli_argv = list(argv) if argv is not None else list(sys.argv[1:])
    header = {
        "schema": "aidan_vision.live_probe_header.v1",
        "created_at": datetime.now(UTC).isoformat(),
        "dry_run": bool(args.dry_run),
        "smoke": bool(args.smoke),
        "lock_dir": str(probe.lock_dir),
        "run_root": str(run_root),
        "request_audit_dir": str(audit_root),
        "lock_hashes": probe.lock_hashes,
        "image_inventory_hash": probe.image_inventory_hash,
        "selected_run_count": len(selected),
        "selected_run_ids": [run["run_id"] for run in selected],
        "registered_compute": probe.estimate,
        "runtime_lock": _runtime_lock_dict(model_config),
        "implementation_hashes": implementation_hashes,
        "provenance": collect_provenance(cli_argv),
    }
    atomic_write_json(run_root / "run_header.json", header)

    if args.dry_run:
        print(
            f"Dry run validated {len(selected)} locked runs at {run_root}; "
            "no model calls started."
        )
        return 0

    smoke_path = run_root / "smoke_gate.json"
    if not args.smoke:
        if not smoke_path.is_file():
            raise SystemExit(
                f"full execution requires a passing smoke_gate.json at {smoke_path}"
            )
        try:
            smoke_gate = _read_json(smoke_path)
        except (OSError, ValueError, json.JSONDecodeError) as error:
            raise SystemExit(f"invalid smoke_gate.json at {smoke_path}: {error}") from error
        if smoke_gate.get("passed") is not True:
            raise SystemExit(
                f"full execution requires a passing smoke_gate.json at {smoke_path}"
            )
        if smoke_gate.get("implementation_hashes") != implementation_hashes:
            raise SystemExit(
                "smoke_gate.json does not match the current implementation; rerun --smoke"
            )

    executor = ProbeExecutor(
        locked_probe=probe,
        run_root=run_root,
        audit_root=audit_root,
        model_config=model_config,
        dependencies=ExecutionDependencies(
            run_fn=run_fn,
            detector_factory=detector_factory,
        ),
    )
    summary = executor.execute(
        selected,
        retry_errors=args.retry_errors,
        continue_on_error=args.continue_on_error,
    )
    if args.smoke:
        gate = check_smoke_gate(run_root)
        atomic_write_json(smoke_path, gate)
        return 0 if gate["passed"] else 1
    return 0 if summary["failed"] == 0 and summary["unattempted"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
