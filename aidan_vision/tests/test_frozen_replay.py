import itertools
import json
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

from PIL import Image

from aidan_vision.benchmarks import frozen_replay as fr
from aidan_vision.request_audit import (
    RequestAuditWriter,
    load_audit_records,
    sanitize_request_payload,
)
from aidan_vision.roi import crop_roi
from aidan_vision.vlm import ROIResult


class FakeServer:
    """Stands in for gemma_server: audits each request and answers deterministically."""

    def __init__(self, audit_root: Path, no_tool_call_for: frozenset[str] = frozenset()):
        self.writer = RequestAuditWriter(audit_root)
        self.ids = itertools.count(1)
        self.no_tool_call_for = no_tool_call_for

    def __call__(self, request: dict, run_tag: str) -> dict:
        request_id = next(self.ids)
        self.writer.write(request_id, run_tag, {**request, "enable_thinking": True})
        localizing = run_tag.endswith("::localize")
        sample_id = run_tag.removeprefix("frozen:").split("::")[0]
        calls = None
        if localizing and sample_id not in self.no_tool_call_for:
            arguments = json.dumps({"prompt": "the red object"})
            calls = [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": fr.TOOL_NAME, "arguments": arguments},
                }
            ]
        self.writer.write_response(
            request_id,
            run_tag,
            {
                "parsed_tool_call_count": len(calls or []),
                "returned_tool_call_count": len(calls or []),
                "finish_reason": "tool_calls" if calls else "stop",
                "eos_reason": "stop_token",
                "content_has_thought_marker": False,
            },
        )
        return {"role": "assistant", "content": None if calls else "(B) blue", "tool_calls": calls}


class FakeDetector:
    def __init__(self):
        self.calls = 0

    def detect_roi(self, image, prompt, extra_images=None):
        self.calls += 1
        img = Image.open(image)
        bbox = (20, 20, 50, 40)
        return ROIResult(crop=crop_roi(img, bbox), bbox=bbox, label="red object")

    def release(self):
        pass


def make_rows(root: Path, layout: list[tuple[int, str, str]]) -> list[dict]:
    rows = []
    for row_index, stratum, category in layout:
        path = root / f"img_{row_index}.png"
        Image.new("RGB", (240, 160), (row_index % 255, 40, 90)).save(path)
        rows.append(
            {
                "sample_id": f"vstar:{row_index}",
                "row_index": row_index,
                "stratum": stratum,
                "category": category,
                "question": "What color is the cup?\n(A) red\n(B) blue",
                "answer_label": "B",
                "image_path": str(path),
            }
        )
    return rows


class GeometryTests(unittest.TestCase):
    def test_shifted_box_keeps_size_and_iou_bound(self):
        selected = (100, 80, 160, 140)
        box = fr.shifted_bbox((640, 480), selected, random.Random(1))
        self.assertEqual((box[2] - box[0], box[3] - box[1]), (60, 60))
        self.assertLessEqual(fr.iou(box, selected), fr.MAX_SHIFT_IOU)
        self.assertTrue(0 <= box[0] and box[2] <= 640 and 0 <= box[1] and box[3] <= 480)

    def test_shift_is_deterministic_per_seed(self):
        selected = (10, 10, 40, 40)
        first = fr.shifted_bbox((400, 300), selected, random.Random("20260810:vstar:31"))
        second = fr.shifted_bbox((400, 300), selected, random.Random("20260810:vstar:31"))
        self.assertEqual(first, second)

    def test_no_shift_when_box_covers_most_of_image(self):
        self.assertIsNone(fr.shifted_bbox((100, 100), (5, 5, 95, 95), random.Random(0)))

    def test_replay_images_share_selected_dimensions(self):
        base = Image.new("RGB", (300, 200), "white")
        selected = Image.new("RGB", (200, 200), "red")
        images = fr.build_replay_images(base, selected, Image.new("RGB", (150, 120), "green"))
        self.assertEqual({image.size for image in images.values()}, {(200, 200)})
        self.assertEqual(images[fr.BLACK].getextrema(), ((0, 0), (0, 0), (0, 0)))
        self.assertIsNone(fr.build_replay_images(base, selected, None)[fr.SHIFTED])


class RequestTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.row = make_rows(self.root, [(30, "primary", "direct_attributes")])[0]
        self.row["image_sha256"] = fr.sha256_file(Path(self.row["image_path"]))

    def _replay_image(self, name: str, color: str) -> Path:
        path = self.root / f"{name}.png"
        Image.new("RGB", (64, 64), color).save(path)
        return path

    def test_replay_histories_differ_only_in_returned_image(self):
        first = fr.replay_request(self.row, self._replay_image("a", "red"))
        second = fr.replay_request(self.row, self._replay_image("b", "blue"))
        self.assertEqual(first["messages"][:-1], second["messages"][:-1])
        self.assertNotEqual(first["messages"][-1], second["messages"][-1])
        self.assertEqual(first["messages"][2]["tool_calls"][0]["function"]["arguments"], "{}")
        self.assertEqual(first["messages"][3]["content"], [{"type": "text", "text": fr.TOOL_TEXT}])
        self.assertIs(first["parallel_tool_calls"], False)

    def test_audit_check_accepts_registered_history_and_rejects_swapped_image(self):
        image = self._replay_image("a", "red")
        payload = sanitize_request_payload(fr.replay_request(self.row, image))
        sha = fr.sha256_file(image)
        self.assertEqual(fr.check_request_audit(payload, self.row, fr.SELECTED, sha), [])
        self.assertIn(
            "replay image differs from the locked replay image",
            fr.check_request_audit(payload, self.row, fr.SELECTED, "0" * 64),
        )

    def test_audit_check_for_direct_requires_no_tools(self):
        payload = sanitize_request_payload(fr.direct_request(self.row))
        self.assertEqual(fr.check_request_audit(payload, self.row, fr.DIRECT, None), [])
        payload["tools"] = [fr.ROI_TOOL_SCHEMA]
        self.assertTrue(fr.check_request_audit(payload, self.row, fr.DIRECT, None))


class LockTests(unittest.TestCase):
    def test_select_rows_enforces_registered_strata(self):
        rows = [
            {
                "sample_id": f"vstar:{i}",
                "row_index": i,
                "category": "direct_attributes" if i < 115 else "relative_position",
            }
            for i in range(191)
        ]
        selected = fr.select_rows(rows)
        self.assertEqual(
            Counter(row["stratum"] for row in selected),
            {"smoke": 2, "primary": 85, "secondary": 76},
        )
        rows[40]["category"] = "relative_position"
        with self.assertRaisesRegex(ValueError, "vstar:40"):
            fr.select_rows(rows)

    def test_condition_orders_are_position_balanced(self):
        orders = fr.condition_orders([f"s{i}" for i in range(120)])
        for position in range(len(fr.CONDITIONS)):
            counts = Counter(order[position] for order in orders.values())
            self.assertEqual(set(counts.values()), {24})

    def test_load_lock_rejects_wrong_digest_and_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = make_rows(root, [(0, "smoke", "direct_attributes")])
            digest = fr.write_lock(root / "lock", rows, "rev")
            self.assertEqual(fr.load_lock(root / "lock", digest).digest, digest)
            with self.assertRaisesRegex(ValueError, "lock digest"):
                fr.load_lock(root / "lock", "0" * 64)
            Image.new("RGB", (240, 160), "black").save(rows[0]["image_path"])
            with self.assertRaisesRegex(ValueError, "image_inventory"):
                fr.load_lock(root / "lock", digest)


class EndToEndTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        rows = make_rows(
            root,
            [
                (0, "smoke", "direct_attributes"),
                (1, "smoke", "direct_attributes"),
                (30, "primary", "direct_attributes"),
                (31, "primary", "direct_attributes"),
                (115, "secondary", "relative_position"),
                (116, "secondary", "relative_position"),
            ],
        )
        self.lock_dir = root / "lock"
        self.out = root / "run"
        self.digest = fr.write_lock(self.lock_dir, rows, "rev")
        patcher = mock.patch.object(fr, "collect_provenance", lambda argv: {})
        patcher.start()
        self.addCleanup(patcher.stop)

    def _run(self, *flags, server=None, detector=None):
        argv = [
            "run",
            "--lock-dir",
            str(self.lock_dir),
            "--lock-digest",
            self.digest,
            "--output-dir",
            str(self.out),
            *flags,
        ]
        server = server or FakeServer(self.out / "request_audit")
        detector = detector or FakeDetector()
        return fr.main(argv, chat=server, detector_factory=lambda: detector)

    def test_dry_run_makes_no_model_calls(self):
        server = mock.Mock()
        self.assertEqual(self._run("--dry-run", server=server), 0)
        server.assert_not_called()

    def test_full_run_requires_passing_smoke_gate(self):
        with self.assertRaises(SystemExit):
            self._run()

    def test_smoke_then_full_run_produces_registered_analysis(self):
        detector = FakeDetector()
        self.assertEqual(self._run("--smoke", detector=detector), 0)
        gate = json.loads((self.out / "smoke_gate.json").read_text())
        self.assertTrue(gate["passed"], gate["errors"])

        self.assertEqual(self._run(detector=detector), 0)
        analysis = json.loads((self.out / "analysis.json").read_text())
        self.assertEqual(set(analysis["decisions"]), {"H6a", "H6b", "H6c"})
        self.assertEqual(analysis["summaries"]["primary"][fr.SELECTED]["accuracy"], 1.0)
        self.assertEqual(fr.observed_calls(self.out), (6 * 6, 6))
        self.assertEqual(detector.calls, 6)

        audits = load_audit_records(self.out / "request_audit", f"frozen:vstar:30::{fr.BLACK}")
        self.assertEqual(len(audits), 1)
        self.assertEqual(
            audits[0]["payload"]["messages"][3]["content"], [{"type": "text", "text": fr.TOOL_TEXT}]
        )

    def test_failed_localization_scores_replays_incorrect_and_still_runs_direct(self):
        self.assertEqual(self._run("--smoke"), 0)
        server = FakeServer(self.out / "request_audit", no_tool_call_for=frozenset({"vstar:31"}))
        server.ids = itertools.count(10_000)
        self.assertEqual(self._run(server=server), 0)
        results = self.out / "results" / "vstar_31"
        for condition in fr.REPLAY_CONDITIONS:
            record = json.loads((results / f"{condition}.json").read_text())
            self.assertEqual(
                (record["failure"], record["correct"], record["answer_calls"]),
                ("replay_unavailable", False, 0),
            )
        direct = json.loads((results / f"{fr.DIRECT}.json").read_text())
        self.assertTrue(direct["correct"])


if __name__ == "__main__":
    unittest.main()
