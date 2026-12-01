import unittest

from aidan_vision.benchmarks.frozen_replay_analysis import (
    DIRECT,
    FULL,
    SELECTED,
    SHIFTED,
    decide,
    exact_mcnemar,
    family_contrasts,
    holm,
)


def contrast(left, right, difference, ci, p_holm):
    return {
        "left": left,
        "right": right,
        "difference": difference,
        "ci95": list(ci),
        "p_holm": p_holm,
    }


class StatisticsTests(unittest.TestCase):
    def test_exact_mcnemar_matches_binomial_tail(self):
        self.assertAlmostEqual(exact_mcnemar(9, 0), 2 / 2**9)
        self.assertAlmostEqual(exact_mcnemar(4, 0), 0.125)
        self.assertEqual(exact_mcnemar(0, 0), 1.0)
        self.assertEqual(exact_mcnemar(3, 5), exact_mcnemar(5, 3))

    def test_holm_is_step_down_and_monotone(self):
        self.assertEqual(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
        self.assertEqual(holm([0.5, 0.9]), [1.0, 1.0])

    def test_family_contrasts_count_discordant_pairs(self):
        rows = []
        for i in range(10):
            rows.append(
                {
                    "sample_id": f"s{i}",
                    "stratum": "primary",
                    "condition": SELECTED,
                    "correct": True,
                    "parse_ok": True,
                }
            )
            for condition in (FULL, SHIFTED, "black_crop_replay", DIRECT):
                rows.append(
                    {
                        "sample_id": f"s{i}",
                        "stratum": "primary",
                        "condition": condition,
                        "correct": i < 5,
                        "parse_ok": True,
                    }
                )
        primary = family_contrasts(rows, "primary")["primary"]
        self.assertEqual([(c["left_only"], c["right_only"]) for c in primary], [(5, 0), (5, 0)])
        self.assertAlmostEqual(primary[0]["difference"], 0.5)
        self.assertEqual(primary[0]["p_holm"], min(1.0, 2 * exact_mcnemar(5, 0)))


class DecisionTests(unittest.TestCase):
    null_flat = [
        contrast(SELECTED, DIRECT, 0.0, (-0.05, 0.05), 1.0),
        contrast(FULL, DIRECT, 0.0, (-0.05, 0.05), 1.0),
        contrast(SHIFTED, DIRECT, 0.0, (-0.05, 0.05), 1.0),
    ]

    def test_h6a_supported_when_both_primary_contrasts_meet_threshold(self):
        primary = [
            contrast(SELECTED, FULL, 0.2, (0.1, 0.3), 0.01),
            contrast(SELECTED, SHIFTED, 0.15, (0.05, 0.25), 0.02),
        ]
        self.assertEqual(decide(primary, self.null_flat)["H6a"], "supported")
        self.assertEqual(decide(primary, self.null_flat)["H6b"], "falsified")

    def test_h6a_falsified_by_nonpositive_contrast_with_upper_bound_at_or_below_zero(self):
        primary = [
            contrast(SELECTED, FULL, -0.1, (-0.2, 0.0), 0.2),
            contrast(SELECTED, SHIFTED, 0.2, (0.1, 0.3), 0.01),
        ]
        self.assertEqual(decide(primary, self.null_flat)["H6a"], "falsified")

    def test_h6b_supported_when_selected_matches_a_control_that_beats_direct(self):
        primary = [
            contrast(SELECTED, FULL, 0.01, (-0.05, 0.07), 1.0),
            contrast(SELECTED, SHIFTED, 0.2, (0.1, 0.3), 0.01),
        ]
        null = [
            contrast(SELECTED, DIRECT, 0.2, (0.1, 0.3), 0.01),
            contrast(FULL, DIRECT, 0.19, (0.09, 0.29), 0.01),
            contrast(SHIFTED, DIRECT, 0.0, (-0.05, 0.05), 1.0),
        ]
        verdicts = decide(primary, null)
        self.assertEqual(
            (verdicts["H6a"], verdicts["H6b"], verdicts["H6c"]),
            ("inconclusive", "supported", "falsified"),
        )

    def test_h6c_supported_when_everything_stays_near_direct(self):
        primary = [
            contrast(SELECTED, FULL, 0.0, (-0.05, 0.05), 1.0),
            contrast(SELECTED, SHIFTED, 0.0, (-0.05, 0.05), 1.0),
        ]
        verdicts = decide(primary, self.null_flat)
        self.assertEqual((verdicts["H6a"], verdicts["H6c"]), ("inconclusive", "supported"))


if __name__ == "__main__":
    unittest.main()
