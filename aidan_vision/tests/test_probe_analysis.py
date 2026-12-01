import unittest

from aidan_vision.benchmarks.probe_analysis import (
    CONTRASTS,
    analyze_complete_probe,
    paired_contrast,
    summarize_results,
)


def row(sample_id, dataset, condition, correct, parse_ok=True):
    return {
        "sample_id": sample_id,
        "dataset": dataset,
        "condition": condition,
        "correct": correct,
        "parse_ok": parse_ok,
    }


class ProbeAnalysisTests(unittest.TestCase):
    def test_summary_reports_accuracy_and_parse_rate(self):
        rows = [
            row("a", "vstar", "direct", True),
            row("b", "vstar", "direct", False, False),
        ]
        self.assertEqual(
            summarize_results(rows),
            {"n": 2, "accuracy": 0.5, "parse_rate": 0.5},
        )

    def test_constant_paired_difference_has_degenerate_interval(self):
        rows = []
        for sample_id in ["a", "b", "c"]:
            rows.append(row(sample_id, "vstar", "iterative_roi_crop_only", True))
            rows.append(row(sample_id, "vstar", "direct", False))
        result = paired_contrast(
            rows,
            left="iterative_roi_crop_only",
            right="direct",
            resamples=200,
            seed=17,
        )
        self.assertEqual(result["n_pairs"], 3)
        self.assertEqual(result["difference"], 1.0)
        self.assertEqual(result["ci95"], [1.0, 1.0])

    def test_complete_analysis_uses_only_three_locked_contrasts(self):
        self.assertEqual(
            CONTRASTS,
            (
                ("iterative_roi_crop_only", "direct"),
                ("iterative_roi_crop_only", "single_roi_crop_only"),
                ("iterative_roi_full_tool", "iterative_roi_crop_only"),
            ),
        )
