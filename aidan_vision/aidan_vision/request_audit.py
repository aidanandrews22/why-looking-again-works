"""Redacted, atomic request auditing for the local answer-model server."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

RUN_TAG_HEADER = "X-Aidan-Run-Tag"
AUDIT_SCHEMA = "aidan_vision.request_audit.v1"
RESPONSE_AUDIT_SCHEMA = "aidan_vision.response_audit.v1"
_ROI_TOOL_NAMES = {"extract_roi", "extract_roi_single_pass"}


def _redact_data_url(value: str) -> dict:
    header, encoded = value.split(",", 1)
    media_type = header.removeprefix("data:").split(";", 1)[0]
    raw = base64.b64decode(encoded, validate=True)
    return {
        "media_type": media_type,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "byte_count": len(raw),
    }


def sanitize_request_payload(value: Any) -> Any:
    """Recursively copy a request while replacing base64 data URLs."""
    if isinstance(value, dict):
        return {key: sanitize_request_payload(item) for key, item in value.items()}
    if isinstance(value, list):
        return [sanitize_request_payload(item) for item in value]
    if isinstance(value, str) and value.startswith("data:") and ";base64," in value:
        return _redact_data_url(value)
    return value


def _run_tag_directory(run_tag: str) -> str:
    safe_prefix = re.sub(r"[^A-Za-z0-9_.-]+", "_", run_tag).strip("._-")[:64]
    safe_prefix = safe_prefix or "untagged"
    digest = hashlib.sha256(run_tag.encode("utf-8")).hexdigest()[:12]
    return f"{safe_prefix}-{digest}"


class RequestAuditWriter:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def write(
        self,
        request_id: int,
        run_tag: str,
        payload: dict,
    ) -> Path:
        directory = self.root / _run_tag_directory(run_tag)
        directory.mkdir(parents=True, exist_ok=True)
        destination = directory / f"request_{request_id:09d}.json"
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        record = {
            "schema": AUDIT_SCHEMA,
            "request_id": int(request_id),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "run_tag": run_tag,
            "payload": sanitize_request_payload(payload),
        }
        temporary.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        os.replace(temporary, destination)
        return destination

    def write_response(self, request_id: int, run_tag: str, outcome: dict) -> Path:
        """Persist server-side generation facts (tool-call truncation, eos reason) for a request."""
        directory = self.root / _run_tag_directory(run_tag)
        directory.mkdir(parents=True, exist_ok=True)
        destination = directory / f"response_{request_id:09d}.json"
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        record = {
            "schema": RESPONSE_AUDIT_SCHEMA,
            "request_id": int(request_id),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "run_tag": run_tag,
            "outcome": outcome,
        }
        temporary.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        os.replace(temporary, destination)
        return destination


def load_audit_records(root: Path, run_tag: str) -> list[dict]:
    return _load_records(root, run_tag, "request_*.json")


def load_response_records(root: Path, run_tag: str) -> list[dict]:
    return _load_records(root, run_tag, "response_*.json")


def _load_records(root: Path, run_tag: str, pattern: str) -> list[dict]:
    directory = Path(root) / _run_tag_directory(run_tag)
    if not directory.exists():
        return []
    return [json.loads(path.read_text()) for path in sorted(directory.glob(pattern))]


def check_serial_tool_policy(records: list[dict]) -> dict:
    errors: list[str] = []
    if not records:
        return {"passed": False, "errors": ["no audit records"]}
    for index, record in enumerate(records, start=1):
        policy = record.get("payload", {}).get("parallel_tool_calls")
        if policy is not False:
            errors.append(
                f"request {index} parallel_tool_calls was not explicitly false"
            )
    return {"passed": not errors, "errors": errors}


def _tool_text(message: dict) -> list[str]:
    content = message.get("content")
    if isinstance(content, str):
        return [content]
    if not isinstance(content, list):
        return []
    return [
        part.get("text")
        for part in content
        if isinstance(part, dict)
        and part.get("type") in {"text", "input_text"}
        and isinstance(part.get("text"), str)
    ]


def _is_redacted_image(part: object) -> bool:
    if not isinstance(part, dict) or part.get("type") not in {
        "image_url",
        "input_image",
    }:
        return False
    image = part.get("image_url")
    if isinstance(image, dict) and set(("media_type", "sha256", "byte_count")) <= image.keys():
        return True
    if isinstance(image, dict):
        url = image.get("url")
        return isinstance(url, dict) and set(
            ("media_type", "sha256", "byte_count")
        ) <= url.keys()
    return False


def check_crop_only_audit(records: list[dict]) -> dict:
    errors: list[str] = []
    if not records:
        return {"passed": False, "errors": ["no audit records"]}

    messages = records[-1].get("payload", {}).get("messages", [])
    if not isinstance(messages, list):
        return {"passed": False, "errors": ["last request has no message list"]}

    roi_calls: list[tuple[int, dict]] = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            continue
        tool_calls = message.get("tool_calls", [])
        if not isinstance(tool_calls, list):
            continue
        for tool_call in tool_calls:
            if not isinstance(tool_call, dict):
                continue
            function = tool_call.get("function", {})
            if isinstance(function, dict) and function.get("name") in _ROI_TOOL_NAMES:
                roi_calls.append((index, function))

    if len(roi_calls) != 1:
        errors.append(f"expected exactly one ROI tool call, found {len(roi_calls)}")
        call_index = -1
    else:
        call_index, function = roi_calls[0]
        if function.get("arguments") != "{}":
            errors.append("ROI tool-call arguments were not exactly '{}'")

    tool_messages: list[tuple[int, dict]] = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or message.get("role") != "tool":
            continue
        tool_messages.append((index, message))
    if len(tool_messages) != 1:
        errors.append(
            f"expected exactly one ROI tool message, found {len(tool_messages)}"
        )
    elif _tool_text(tool_messages[0][1]) != ["ROI image returned."]:
        errors.append("ROI tool message was not exactly 'ROI image returned.'")

    image_after_call = False
    for index, message in enumerate(messages):
        if index <= call_index or not isinstance(message, dict):
            continue
        if message.get("role") != "user" or not isinstance(message.get("content"), list):
            continue
        if any(_is_redacted_image(part) for part in message["content"]):
            image_after_call = True
            break
    if not image_after_call:
        errors.append("no redacted ROI image found in a later user message")

    return {"passed": not errors, "errors": errors}
