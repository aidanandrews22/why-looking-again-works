import random
import unittest

import torch

from aidan_vision.benchmarks import mechanism_whitebox as wb
from aidan_vision.benchmarks.paper_audit_analysis import FULL, ORACLE


class GeometryTests(unittest.TestCase):
    def test_token_indices_scale_the_box_and_fall_back_to_the_centre_cell(self):
        # 4 x 6 merged grid over a 168 x 112 encoded image of a 336 x 224 native one.
        self.assertEqual(wb.token_indices((4, 6), (168, 112), (336, 224), (0, 0, 112, 112)), [0, 1, 6, 7])
        self.assertEqual(wb.token_indices((4, 6), (168, 112), (336, 224), (300, 200, 302, 202)), [23])

    def test_item_geometry_matches_crop_roi_and_caps_f(self):
        row = {"sample_id": "zoombench:1", "image_size": [2000, 1000], "gt_boxes": [[100, 100, 150, 150]]}
        geometry = wb.item_geometry(row)
        self.assertEqual(geometry["crop_side"], 1000)
        self.assertLess(geometry["lowres_factor"], 1)
        self.assertIsNotNone(geometry["shifted_box"])
        whole = {"sample_id": "zoombench:2", "image_size": [400, 400], "gt_boxes": [[0, 0, 400, 400]]}
        self.assertEqual(wb.item_geometry(whole)["lowres_factor"], 1.0)

    def test_calibration_split_is_seeded_and_a_fifth(self):
        ids = [f"zoombench:{i}" for i in range(620)]
        first = wb.calibration_ids(ids)
        self.assertEqual(len(first), 124)
        self.assertEqual(first, wb.calibration_ids(list(reversed(ids))))


class ReadoutTests(unittest.TestCase):
    def test_distinguishing_tokens_drop_shared_prefixes(self):
        plus, minus = wb.distinguishing_tokens({"A": {1, 2, 3}, "B": {1, 2, 4}, "C": {1, 5}}, "A")
        self.assertEqual((plus, minus), ([3], [4, 5]))

    def test_local_scores_follow_velens_eq1(self):
        lens = torch.tensor([[2.0, 1.0, 3.0], [0.0, -1.0, -2.0]])  # one T+ column, two T- columns
        self.assertEqual(wb.local_scores(lens, 1).tolist(), [0.5, 1.0])

    def test_enrichment_and_auc(self):
        self.assertAlmostEqual(wb.enrichment([0.5, 0.25, 0.25, 0.0], [0]), 2.0)
        self.assertEqual(wb.auc([0.1, 0.4, 0.35, 0.8], [False, False, True, True]), 0.75)
        self.assertEqual(wb.auc([1.0, 1.0], [True, False]), 0.5)
        self.assertIsNone(wb.auc([1.0], [True]))

    def test_hooks_bias_is_causal_blocks_and_steers_only_in_window(self):
        hooks = wb.Hooks(slice(1, 3), 5, block=[1], steer=[2], steer_layers=frozenset({0}), beta=2.0)
        like = torch.zeros(1, dtype=torch.float32)
        low = torch.finfo(torch.float32).min
        steered, plain = hooks.bias(0, like)[0, 0], hooks.bias(1, like)[0, 0]
        self.assertEqual(plain[0, 1].item(), low)  # causal
        self.assertEqual(plain[3, 1].item(), low)  # text cannot see a blocked image token
        self.assertEqual(plain[2, 1].item(), 0.0)  # image tokens still see each other
        self.assertEqual(steered[4, 2].item(), 2.0)
        self.assertEqual(plain[4, 2].item(), 0.0)
        self.assertIsNone(wb.Hooks(slice(1, 3), 5).bias(0, like))


def _record(sample_id: str, correct: dict[str, bool], enrich: float = 1.0, evidence: float = 0.5) -> dict:
    layers = 3
    return {
        "sample_id": sample_id,
        "answers": {c: {"correct": v} for c, v in correct.items()},
        "m1_enrichment": {c: [enrich] * layers for c in (FULL, wb.MASKED, wb.BOXED)},
        "m5_scores": {FULL: {"target": [evidence] * layers, "shifted": [0.2] * layers}, ORACLE: {"target": [0.9] * layers}, wb.MASKED: {"target": [evidence] * layers, "shifted": [0.2] * layers}},
        "m3_grid": {f"{w}:{b}": {"correct": w == "last" and b == 2.0} for w, b in wb.steer_grid()},
        "sinks": {"attention_share": 0.3},
        "geometry": {"n_shifted": 4},
        "seconds": 1.0,
    }


class SelectionAndAnalysisTests(unittest.TestCase):
    def test_select_picks_the_best_grid_setting_and_a_shifted_quantile(self):
        records = [_record(f"z:{i}", {FULL: i % 2 == 0}, enrich=float(i % 2 == 0)) for i in range(10)]
        selection = wb.select(records, n_layers=3)
        self.assertEqual((selection["m3"]["window"], selection["m3"]["beta"]), ("last", 2.0))
        self.assertEqual(selection["m1"]["auc"]["all"], 1.0)
        self.assertAlmostEqual(selection["m5"]["tau"], 0.2)

    def test_analysis_applies_gate_g_and_the_h19_h20_rules(self):
        rng = random.Random(0)
        records = []
        for i in range(200):
            oracle = rng.random() < 0.8
            full = rng.random() < 0.4
            records.append(
                _record(
                    f"z:{i}",
                    {FULL: full, ORACLE: oracle, wb.CROP_LOWRES: full, wb.MASKED: full, wb.BOXED: full, "iso_target": oracle, "iso_shifted": full,
                     "steer_target": oracle, "steer_shifted": full, "patch_target": full, "patch_shifted": full},
                    evidence=0.9 if i % 2 else 0.1,
                )
            )
        selection = {"m1": {"window": "all"}, "m5": {"window": "all", "tau": 0.5}}
        result = wb.analyze_budget(records, selection, n_layers=3, seed=1)
        self.assertTrue(result["gate_g"]["passed"])
        self.assertEqual(result["H19"]["decision"], "supported")
        self.assertAlmostEqual(result["H19"]["recovery"]["estimate"], 1.0)
        self.assertEqual(result["H20"]["decision"], "supported")
        self.assertEqual(result["M5"]["evidence_positive_rate"][FULL], 0.5)


if __name__ == "__main__":
    unittest.main()
