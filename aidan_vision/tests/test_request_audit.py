import base64
import hashlib
import tempfile
import unittest
from pathlib import Path

from aidan_vision.request_audit import (
    RequestAuditWriter,
    check_crop_only_audit,
    check_serial_tool_policy,
    load_audit_records,
    sanitize_request_payload,
)


class RequestAuditTests(unittest.TestCase):
    def test_serial_tool_policy_requires_explicit_false_on_every_request(self):
        valid = [
            {"payload": {"parallel_tool_calls": False}},
            {"payload": {"parallel_tool_calls": False}},
        ]
        self.assertEqual(
            check_serial_tool_policy(valid),
            {"passed": True, "errors": []},
        )

        for invalid in (
            [{"payload": {}}],
            [{"payload": {"parallel_tool_calls": True}}],
            valid + [{"payload": {}}],
        ):
            with self.subTest(invalid=invalid):
                result = check_serial_tool_policy(invalid)
                self.assertFalse(result["passed"])
                self.assertTrue(result["errors"])

    def test_data_url_is_replaced_by_hash_and_byte_count(self):
        raw = b"image-bytes"
        payload = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/png;base64,"
                                + base64.b64encode(raw).decode()
                            },
                        }
                    ],
                }
            ]
        }
        clean = sanitize_request_payload(payload)
        image = clean["messages"][0]["content"][0]["image_url"]["url"]
        self.assertEqual(image["media_type"], "image/png")
        self.assertEqual(image["byte_count"], len(raw))
        self.assertEqual(image["sha256"], hashlib.sha256(raw).hexdigest())
        self.assertNotIn(base64.b64encode(raw).decode(), repr(clean))

    def test_writer_persists_atomic_records_by_run_tag(self):
        with tempfile.TemporaryDirectory() as td:
            writer = RequestAuditWriter(Path(td))
            writer.write(
                1,
                "vstar:0::single::attempt_001",
                {"model": "gemma", "messages": []},
            )
            records = load_audit_records(
                Path(td),
                "vstar:0::single::attempt_001",
            )
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["request_id"], 1)

    def test_crop_only_gate_checks_structure_not_free_text_reasoning(self):
        records = [
            {
                "payload": {
                    "messages": [
                        {
                            "role": "assistant",
                            "reasoning_content": "I should zoom the glove",
                            "tool_calls": [
                                {
                                    "type": "function",
                                    "function": {
                                        "name": "extract_roi_single_pass",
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
                                        "url": {
                                            "media_type": "image/png",
                                            "sha256": "abc",
                                            "byte_count": 3,
                                        }
                                    },
                                }
                            ],
                        },
                    ]
                }
            }
        ]
        self.assertEqual(
            check_crop_only_audit(records),
            {"passed": True, "errors": []},
        )

    def test_crop_only_gate_rejects_an_extra_metadata_tool_message(self):
        records = [
            {
                "payload": {
                    "messages": [
                        {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "type": "function",
                                    "function": {
                                        "name": "extract_roi_single_pass",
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
                            "role": "tool",
                            "content": [
                                {
                                    "type": "text",
                                    "text": "bbox=[1,2,3,4]; label=glove",
                                }
                            ],
                        },
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": {
                                            "media_type": "image/png",
                                            "sha256": "abc",
                                            "byte_count": 3,
                                        }
                                    },
                                }
                            ],
                        },
                    ]
                }
            }
        ]
        result = check_crop_only_audit(records)
        self.assertFalse(result["passed"])
        self.assertTrue(any("tool message" in error for error in result["errors"]))
