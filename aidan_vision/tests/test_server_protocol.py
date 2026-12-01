import json
import unittest

from aidan_vision.server_protocol import enforce_serial_tool_calls, parse_qwen_output


class ServerProtocolTests(unittest.TestCase):
    def test_false_parallel_policy_keeps_only_the_first_call(self):
        calls = [{"id": "first"}, {"id": "second"}]
        self.assertEqual(
            enforce_serial_tool_calls(calls, False),
            [{"id": "first"}],
        )

    def test_unspecified_or_enabled_policy_preserves_calls(self):
        calls = [{"id": "first"}, {"id": "second"}]
        self.assertEqual(enforce_serial_tool_calls(calls, None), calls)
        self.assertEqual(enforce_serial_tool_calls(calls, True), calls)
        self.assertIsNone(enforce_serial_tool_calls(None, False))


class QwenOutputTests(unittest.TestCase):
    def test_thinking_answer_and_tool_call_are_split(self):
        text = (
            "The glove is small.\n</think>\n\n<tool_call>\n<function=extract_roi_single_pass>\n"
            "<parameter=prompt>\nthe blue glove\n</parameter>\n</function>\n</tool_call>"
        )
        reasoning, content, calls = parse_qwen_output(text)
        self.assertEqual((reasoning, content), ("The glove is small.", None))
        self.assertEqual(calls[0]["function"]["name"], "extract_roi_single_pass")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"prompt": "the blue glove"})

    def test_answer_after_thinking(self):
        self.assertEqual(parse_qwen_output("ok\n</think>\n\n(A) rubber<|im_end|>"), ("ok", "(A) rubber", None))

    def test_unfinished_thinking_has_no_content(self):
        self.assertEqual(parse_qwen_output("still thinking about B"), ("still thinking about B", None, None))
