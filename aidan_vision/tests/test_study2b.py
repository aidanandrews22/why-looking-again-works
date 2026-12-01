import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from aidan_vision.benchmarks import paper_audit as pa
from aidan_vision.benchmarks import study2b as s2b

from .test_paper_audit import GEMMA, LUNA, MODELS, FakeEndToEnd, FakeGrounder, FakePlanner, make_items

REASONING = [{"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "Look at the cup."}], "encrypted_content": "enc"}]


class ReasoningPlanner(FakePlanner):
    """FakePlanner that also returns reasoning items, as `reasoning_chat` does."""

    def __call__(self, request: dict, run_tag: str) -> dict:
        return {**super().__call__(request, run_tag), "reasoning_items": REASONING}


class ThinkingPlanner(FakePlanner):
    """FakePlanner with server audits that also returns its pre-call thinking, as `qwen_chat` does."""

    def __call__(self, request: dict, run_tag: str) -> dict:
        return {**super().__call__(request, run_tag), "reasoning_text": "I should check the cup."}


class ZoomPrefixTests(unittest.TestCase):
    def test_strips_only_the_leading_zoom_instruction(self):
        for query, phrase in (
            ("Zoom in on the fork at the lower right", "the fork at the lower right"),
            ("zoom into the clock", "the clock"),
            ("The woman in a coat", "The woman in a coat"),
        ):
            self.assertEqual(s2b.ZOOM_PREFIX.sub("", query), phrase)


class Study2bTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        patcher = mock.patch.object(pa, "_provenance", lambda argv: {})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.s2_lock, self.s2_run = root / "s2lock", root / "s2run"
        digest = pa.write_lock(self.s2_lock, make_items(root), MODELS, {"zoombench": "z", "treebench": "t"})
        gemma = FakePlanner(self.s2_run / "request_audit")
        for flags in (["--smoke", "--planner", "gemma"], ["--smoke", "--planner", "luna"], ["--smoke", "--grounder-alone"], None,
                      ["--planner", "gemma"], ["--planner", "luna"], ["--grounder-alone"]):
            argv = ["gate"] if flags is None else ["run", *flags]
            pa.main(
                [*argv, "--lock-dir", str(self.s2_lock), "--lock-digest", digest, "--output-dir", str(self.s2_run)],
                chats={"gemma": gemma, "luna": FakePlanner()},
                detector_factories={"qwen25": FakeGrounder, "qwen3vl": FakeGrounder},
                end_to_end={"gemma": FakeEndToEnd(gemma), "luna": FakeEndToEnd()},
                vram_reader=lambda: [{"index": 0, "used_mib": 1000, "total_mib": 32000}],
            )
        pa.main(["analyze", "--lock-dir", str(self.s2_lock), "--lock-digest", digest, "--output-dir", str(self.s2_run)])
        prereg = root / "prereg.md"
        prereg.write_text("design")
        self.lock_dir, self.out = root / "lock", root / "run"
        self.digest = s2b.write_lock(self.lock_dir, self.s2_lock, digest, self.s2_run, prereg)
        self.lock = s2b.load_lock(self.lock_dir, self.digest)

    def test_part_a_replays_reasoning_only_where_registered(self):
        chat = ReasoningPlanner()
        rows = [r for r in self.lock.study2.manifest if r["benchmark"] == "zoombench"]
        s2b.ReasoningRunner(self.lock, "a", self.out / "a", pa.MAIN, chat).execute(rows)
        prefix = f"s2b:a:main:luna:{rows[0]['sample_id']}::"
        by_condition = {tag[len(prefix):]: request for tag, request in chat.requests if tag.startswith(prefix)}
        self.assertTrue(by_condition["localize"]["capture_reasoning"])
        self.assertEqual(by_condition[s2b.SCAFFOLD_REASONING]["prior_reasoning"], REASONING)
        self.assertEqual(by_condition[s2b.ORACLE_REASONING]["prior_reasoning"], REASONING)
        self.assertEqual(by_condition[s2b.SCAFFOLD_SUMMARY]["prior_text"], "Look at the cup.")
        for condition in (pa.SCAFFOLD, pa.ORACLE, pa.DIRECT):
            self.assertNotIn("prior_reasoning", by_condition[condition])
        self.assertEqual(by_condition[pa.SCAFFOLD]["messages"][-1]["content"][0]["text"], pa.SKIPPED_TEXT)
        result = s2b.analyze_reasoning(self.lock, self.out, "a")
        self.assertEqual(set(result["decisions"]), {"H22", "H23"})

    def test_part_a2_replays_visible_thinking_as_assistant_text(self):
        # The fixture has no Qwen3.8; Gemma's server-audited fake stands in for it.
        with mock.patch.object(s2b, "QWEN", "gemma"):
            prereg = Path(self._tmp.name) / "amendment.md"
            prereg.write_text("a2")
            digest = s2b.write_amendment(Path(self._tmp.name) / "a2lock", self.lock, prereg)
            lock = s2b.load_lock(self.lock_dir, self.digest, (Path(self._tmp.name) / "a2lock", digest))
            server = ThinkingPlanner(self.out / "a2" / "request_audit")
            rows = [r for r in lock.study2.manifest if r["benchmark"] == "zoombench"]
            s2b.ReasoningRunner(lock, "a2", self.out / "a2", pa.MAIN, server).execute(rows)
            prefix = f"s2b:a2:main:gemma:{rows[0]['sample_id']}::"
            sent = {tag[len(prefix):]: request for tag, request in server.requests if tag.startswith(prefix)}
            self.assertEqual(sent[s2b.SCAFFOLD_TEXT]["messages"][2]["content"], "I should check the cup.")
            self.assertEqual(sent[s2b.ORACLE_TEXT]["messages"][2]["content"], "I should check the cup.")
            self.assertIsNone(sent[pa.SCAFFOLD]["messages"][2]["content"])
            result = s2b.analyze_reasoning(lock, self.out, "a2")
            self.assertEqual(result["empty_reasoning"], 0)
            self.assertEqual(result["failures"][s2b.SCAFFOLD_TEXT], 0)

    def test_part_b_regrounds_luna_queries_and_pairs_with_study2_rows(self):
        grounder = FakeGrounder(bbox=(30, 30, 60, 50), label="cup")
        rows = list(self.lock.study2.manifest)
        s2b.part_b_runner(self.lock, self.out / "b", pa.MAIN, FakePlanner(), lambda: grounder).execute(rows)
        root = self.out / "b" / pa.MAIN / "luna@florence2"
        self.assertEqual(len(list((root / "localization").glob("*.json"))), len(rows))
        self.assertEqual({p.stem for p in (root / "results").glob("*/*.json")}, set(pa.GROUNDED_CONDITIONS))
        self.assertEqual(grounder.prompts[0], "the red object")
        result = s2b.analyze_part_b(self.lock, self.out)
        self.assertEqual(set(result), {"zoombench", "treebench"})
        self.assertIn(result["zoombench"]["decision"], {"supported", "falsified", "inconclusive"})


if __name__ == "__main__":
    unittest.main()
