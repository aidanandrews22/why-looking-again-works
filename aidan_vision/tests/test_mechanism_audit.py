import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from aidan_vision.benchmarks import mechanism_audit as ma
from aidan_vision.benchmarks import mechanism_audit_analysis as maa
from aidan_vision.benchmarks import paper_audit as pa
from aidan_vision.benchmarks.frozen_replay import iou, shifted_bbox
from aidan_vision.request_audit import load_audit_records

from .test_paper_audit import GEMMA, LUNA, MODELS, FakeEndToEnd, FakeGrounder, FakePlanner, make_items

ARMS = {
    "arms": [
        {"history_from": "gemma", "anchors": False, "planner": GEMMA},
        {
            "history_from": "gemma",
            "anchors": True,
            "vision_max_soft_tokens": 1120,
            "planner": {**GEMMA, "name": "gemma1120", "base_url": "http://127.0.0.1:1236/v1"},
        },
        {"history_from": "luna", "anchors": False, "planner": LUNA},
    ]
}


def _row(size=(400, 300), box=(100.0, 120.0, 140.0, 150.0)) -> dict:
    return {"sample_id": "zoombench:7", "image_size": list(size), "gt_boxes": [list(box)]}


class GeometryTests(unittest.TestCase):
    def test_first_distractor_is_study2_shift(self):
        target = (100, 120, 140, 150)
        (first, *_) = ma.distractor_boxes((400, 300), target, random.Random("s"))
        self.assertEqual(first, shifted_bbox((400, 300), target, random.Random("s")))

    def test_distractors_overlap_nothing_beyond_the_bound(self):
        target = (100, 120, 140, 150)
        boxes = ma.distractor_boxes((400, 300), target, random.Random(1))
        self.assertEqual(len(boxes), ma.N_DISTRACTORS)
        for a, b in [(target, d) for d in boxes] + [(a, b) for i, a in enumerate(boxes) for b in boxes[i + 1 :]]:
            self.assertLessEqual(iou(a, b), ma.MAX_SHIFT_IOU)
        self.assertEqual({(b[2] - b[0], b[3] - b[1]) for b in boxes}, {(40, 30)})

    def test_crowded_image_gets_fewer_distractors(self):
        self.assertEqual(ma.distractor_boxes((100, 100), (10, 10, 70, 70), random.Random(0)), [])
        geometry = ma.item_geometry(_row((100, 100), (10.0, 10.0, 70.0, 70.0)))
        self.assertEqual((geometry["distractor_boxes"], geometry["target_slot"]), ([], 0))

    def test_lowres_factor_is_padded_side_over_longer_side(self):
        geometry = ma.item_geometry(_row())
        side = geometry["padded_box"][2] - geometry["padded_box"][0]
        self.assertAlmostEqual(geometry["lowres_factor"], side / 400)
        self.assertEqual(ma.item_geometry(_row((100, 80), (0.0, 0.0, 100.0, 80.0)))["lowres_factor"], 1.0)

    def test_condition_images_put_the_target_at_its_slot(self):
        geometry = {"distractor_boxes": [[0, 0, 1, 1]] * 3, "target_slot": 2}
        self.assertEqual(ma.condition_images(ma.DISTRACTORS, geometry), ["distractor_0", "distractor_1", "oracle_crop", "distractor_2"])
        self.assertEqual(ma.condition_images(ma.DISTRACTORS_BOXED, geometry)[2], ma.FRAMED)
        self.assertEqual(ma.condition_images(ma.MASKED, geometry), [ma.MASKED])


class EvidenceImageTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = Path(self._tmp.name) / "base.png"
        image = Image.new("RGB", (400, 300))
        image.putdata([(x % 256, y % 256, (x * y) % 256) for y in range(300) for x in range(400)])
        image.save(self.path)
        self.row = {**_row(), "image_path": str(self.path)}
        self.geometry = ma.item_geometry(self.row)
        self.images = ma.evidence_images(self.row, self.geometry, (300, 300))

    def test_every_image_has_the_evidence_size(self):
        self.assertEqual({image.size for image in self.images.values()}, {(300, 300)})
        self.assertEqual(len([n for n in self.images if n.startswith("distractor_")]), ma.N_DISTRACTORS)

    def test_masks_and_outline_spare_the_target(self):
        base = Image.open(self.path).convert("RGB")
        x1, y1, *_ = self.geometry["padded_box"]
        full = pa.letterbox(base, (300, 300))
        scale = 300 / 400
        inside = (round((x1 + 5) * scale), round((y1 + 5) * scale + 37.5))
        outside = (5, 60)
        for name in (ma.MASKED, ma.MASKED_BLUR, ma.BOXED):
            self.assertEqual(self.images[name].getpixel(inside), full.getpixel(inside), name)
        self.assertEqual(self.images[ma.MASKED].getpixel(outside), ma.GRAY)
        self.assertEqual(self.images[ma.BOXED].getpixel(outside), full.getpixel(outside))
        self.assertEqual(self.images[ma.FRAMED].getpixel((0, 0)), ma.RED)

    def test_lowres_degrades_only_when_the_crop_adds_resolution(self):
        self.assertLess(self.geometry["lowres_factor"], 1)
        self.assertNotEqual(self.images[ma.CROP_LOWRES].tobytes(), self.images[pa.ORACLE].tobytes())
        same = ma.evidence_images(self.row, {**self.geometry, "lowres_factor": 1.0}, (300, 300))
        self.assertEqual(same[ma.CROP_LOWRES].tobytes(), same[pa.ORACLE].tobytes())


class LockAndRunTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        patcher = mock.patch.object(pa, "_provenance", lambda argv: {})
        patcher.start()
        self.addCleanup(patcher.stop)
        # A complete Study 2 run on fake models supplies the histories and anchors.
        self.study2_lock, self.study2_run = root / "s2lock", root / "s2run"
        s2_digest = pa.write_lock(self.study2_lock, make_items(root), MODELS, {"zoombench": "z", "treebench": "t"})
        gemma2 = FakePlanner(self.study2_run / "request_audit")
        for flags in (["--smoke", "--planner", "gemma"], ["--smoke", "--planner", "luna"], ["--smoke", "--grounder-alone"], None, ["--planner", "gemma"], ["--planner", "luna"]):
            argv = ["gate"] if flags is None else ["run", *flags]
            pa.main(
                [*argv, "--lock-dir", str(self.study2_lock), "--lock-digest", s2_digest, "--output-dir", str(self.study2_run)],
                chats={"gemma": gemma2, "luna": FakePlanner()},
                detector_factories={"qwen25": FakeGrounder, "qwen3vl": FakeGrounder},
                end_to_end={"gemma": FakeEndToEnd(gemma2), "luna": FakeEndToEnd()},
                vram_reader=lambda: [{"index": 0, "used_mib": 1000, "total_mib": 32000}],
            )
        self.prereg = root / "prereg.md"
        self.prereg.write_text("design")
        self.lock_dir, self.out = root / "lock", root / "run"
        self.digest = ma.write_lock(self.lock_dir, self.study2_lock, s2_digest, self.study2_run, ARMS, self.prereg, workers=2)
        self.gemma = FakePlanner(self.out / "request_audit")
        self.luna = FakePlanner()

    def _main(self, command, *flags, vram=None):
        argv = [command, "--lock-dir", str(self.lock_dir), "--lock-digest", self.digest, "--output-dir", str(self.out), *flags]
        return ma.main(
            argv,
            chats={"gemma": self.gemma, "gemma1120": self.gemma, "luna": self.luna},
            vram_reader=lambda: vram or [{"index": 0, "used_mib": 1000, "total_mib": 32000}, {"index": 1, "used_mib": 24000, "total_mib": 24564}],
        )

    def _preflight(self, tokens=1120):
        ma.atomic_write_json(self.out / "server_preflight" / "gemma1120.json", {"max_soft_tokens": tokens})

    def test_lock_freezes_zoombench_and_reproduces_study2_anchors(self):
        lock = ma.load_lock(self.lock_dir, self.digest)
        self.assertEqual({r["benchmark"] for r in lock.manifest}, {"zoombench"})
        self.assertEqual(lock.plan["smoke_ids"], ["zoombench:2", "zoombench:3"])  # Study 2's ZoomBench smoke rows
        self.assertEqual(set(lock.plan["condition_order"]["gemma1120"]["zoombench:0"]), set(ma.NEW_CONDITIONS + ma.ANCHOR_CONDITIONS))
        self.assertEqual(lock.plan["caps"]["gemma"]["planner_calls"], 37)  # (4 + 2) x 6, plus 1% slack
        (self.lock_dir / "evidence.json").write_text("{}")
        with self.assertRaises(ValueError):
            ma.load_lock(self.lock_dir, self.digest)

    def test_smoke_gate_then_main_run(self):
        with self.assertRaises(SystemExit):
            self._main("run", "--arm", "gemma")
        for arm in ("gemma", "gemma1120", "luna"):
            self.assertEqual(self._main("run", "--smoke", "--arm", arm), 0)
        self.assertEqual(self._main("gate"), 1)  # no server preflight for the 1,120-token arm
        self._preflight()
        self.assertEqual(self._main("gate"), 0, json.loads((self.out / "smoke_gate.json").read_text())["errors"])
        for arm in ("gemma", "gemma1120", "luna"):
            self.assertEqual(self._main("run", "--arm", arm), 0)
        self.assertEqual(ma.planner_totals(self.out, "gemma1120")["planner_calls"], (4 + 2) * 9)
        tag = "mech:main:gemma:zoombench:0::distractor_set_boxed"
        (payload,) = [r["payload"] for r in load_audit_records(self.out / "request_audit", tag)]
        self.assertEqual(payload["messages"][2]["tool_calls"][0]["function"]["arguments"], "{}")
        self.assertEqual(payload["messages"][3]["content"], [{"type": "text", "text": pa.TOOL_TEXT}])
        geometry = ma.load_lock(self.lock_dir, self.digest).plan["geometry"]["zoombench:0"]
        self.assertEqual(len(payload["messages"][-1]["content"]), len(geometry["distractor_boxes"]) + 1)
        direct = json.loads((self.out / "main/gemma1120/results/zoombench_0/direct_one_turn.json").read_text())
        self.assertEqual(direct["planner_calls"], 1)

    def test_analysis_waits_for_study2_then_pairs_reused_anchors(self):
        self._run_all_arms()
        lock = ma.load_lock(self.lock_dir, self.digest)
        self.assertIsNone(maa.collect_results(lock, self.out))  # Study 2 not analyzed yet
        (self.study2_run / "analysis.json").write_text("{}")
        rows = maa.collect_results(lock, self.out)
        gemma = [r for r in rows if r["planner"] == "gemma"]
        self.assertEqual({r["condition"] for r in gemma}, set(maa.CONDITIONS))
        self.assertTrue(all(r["run_tag"].startswith("mech:") == (r["condition"] in ma.NEW_CONDITIONS) for r in gemma))
        analysis = maa.analyze_mechanism_audit(rows, lock)
        self.assertEqual(set(analysis["arms"]), {"gemma", "gemma1120", "luna"})
        family = analysis["arms"]["gemma"]["family"]
        self.assertEqual(list(family), list(maa.FAMILY))
        self.assertTrue(all("p_holm" in c for c in family.values()))
        self.assertEqual(set(analysis["H18"]["decisions"]), {"H18a", "H18b", "H18c"})
        self.assertEqual(set(analysis["cross_planner"]), {"luna"})

    def _run_all_arms(self):
        for arm in ("gemma", "gemma1120", "luna"):
            self._main("run", "--smoke", "--arm", arm)
        self._preflight()
        self._main("gate")
        for arm in ("gemma", "gemma1120", "luna"):
            self._main("run", "--arm", arm)

    def test_failed_study2_localization_scores_incorrect_without_a_call(self):
        lock = ma.load_lock(self.lock_dir, self.digest)
        lock.plan["histories"]["gemma"]["zoombench:1"] = {"state": "error", "evidence_size": None}
        runner = ma.ArmRunner(lock, self.out, ma.MAIN, "gemma", self.gemma)
        row = next(r for r in lock.manifest if r["sample_id"] == "zoombench:1")
        record = runner.answer(row, ma.MASKED)
        self.assertEqual((record["failure"], record["correct"], record["planner_calls"]), ("replay_unavailable", False, 0))

    def test_gate_flags_wrong_budget_and_low_vram(self):
        for arm in ("gemma", "gemma1120", "luna"):
            self._main("run", "--smoke", "--arm", arm, vram=[{"index": 0, "used_mib": 31900, "total_mib": 32000}])
        self._preflight(280)
        self.assertEqual(self._main("gate"), 1)
        errors = json.loads((self.out / "smoke_gate.json").read_text())["errors"]
        self.assertTrue(any("max_soft_tokens 280" in e for e in errors), errors)
        self.assertTrue(any("VRAM headroom" in e for e in errors), errors)



class AnalysisTests(unittest.TestCase):
    ROWS = [
        {"sample_id": str(i), "condition": c, "correct": ok}
        for i in range(4)
        for c, ok in ((ma.BOXED, True), (pa.FULL, i < 1), (ma.DISTRACTORS_BOXED, i < 2), (ma.DISTRACTORS, i < 2))
    ]

    def test_combination_is_a_paired_mean(self):
        result = maa.combination(self.ROWS, {ma.BOXED: 1.0, pa.FULL: -1.0}, 0)
        self.assertEqual((result["n_items"], result["estimate"]), (4, 0.75))
        self.assertIsNone(maa.combination(self.ROWS, {ma.MASKED: 1.0}, 0))

    def test_orderings_disagree_when_pointer_shares_differ(self):
        rows = self.ROWS + [{"sample_id": str(i), "condition": pa.ORACLE, "correct": True} for i in range(4)]
        agreement = maa.decomposition(rows, 0)["agreement"]["pointer"]
        self.assertEqual(agreement["a_minus_b"]["estimate"], 0.75)
        self.assertFalse(agreement["agree"])

    def test_information_gap_squares_the_linear_downscale(self):
        item = {"image_size": [4000, 2000]}
        self.assertAlmostEqual(maa.information_gap(item, (1000, 1000), 10**6), 16.0)
        self.assertAlmostEqual(maa.information_gap(item, (1000, 1000), 250_000), 64.0)

    def test_h17_is_two_sided(self):
        negative = {"difference": -0.08, "ci95": [-0.12, -0.04], "p_holm": 0.001}
        self.assertEqual(maa.contrast_verdict("H17", negative), "supported_negative")
        self.assertEqual(maa.contrast_verdict("H14", negative), "inconclusive")


if __name__ == "__main__":
    unittest.main()
