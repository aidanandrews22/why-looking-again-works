import unittest

from aidan_vision.benchmarks.probe_score import (
    parse_leading_option_label,
    parse_option_label,
    score_leading_option,
    score_option,
)


class LeadingOptionTests(unittest.TestCase):
    def test_accepts_leading_option_with_trailing_choice_text(self):
        cases = {"B": "B", "(B) blue": "B", "B. blue": "B", "B) blue": "B", " c\n": "C"}
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(parse_leading_option_label(raw), expected)

    def test_rejects_prose_and_thought_channel_leakage(self):
        for raw in ["The answer is B", "blue", "", "Blue", "<|channel>thought\nB", "B <channel|>"]:
            with self.subTest(raw=raw):
                self.assertIsNone(parse_leading_option_label(raw))

    def test_score_leading_option_marks_parse_failures_incorrect(self):
        self.assertTrue(score_leading_option("(B) blue", "B").correct)
        self.assertFalse(score_leading_option("blue", "B").parse_ok)


class ProbeScoreTests(unittest.TestCase):
    def test_accepts_only_registered_short_forms(self):
        cases = {"A": "A", " a ": "A", "(B)": "B", " c.\n": "C", "F": "F"}
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(parse_option_label(raw), expected)

    def test_rejects_prose_choice_text_and_ambiguous_forms(self):
        for raw in ["Answer: A", "rubber", "A or B", "(A).", "A)", "", "G"]:
            with self.subTest(raw=raw):
                self.assertIsNone(parse_option_label(raw))

    def test_score_records_parse_failure_as_incorrect(self):
        score = score_option("The answer is A", "A")
        self.assertEqual(
            score.to_dict(),
            {
                "raw_prediction": "The answer is A",
                "expected_label": "A",
                "parsed_label": None,
                "parse_ok": False,
                "correct": False,
            },
        )

    def test_expected_label_must_be_one_bare_registered_letter(self):
        with self.assertRaisesRegex(ValueError, "expected_label"):
            score_option("A", "(A)")
