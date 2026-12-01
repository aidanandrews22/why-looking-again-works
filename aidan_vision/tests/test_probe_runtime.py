import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from aidan_vision import agent as agent_mod
from aidan_vision.config import OASConfig, public_config_dict
from aidan_vision.model_lock import AGENT_REVISION, DETECTOR_REVISION
from aidan_vision.vlm.local import _generation_kwargs


class ProbeRuntimeTests(unittest.TestCase):
    def test_local_client_has_zero_retries_timeout_and_run_tag(self):
        config = OASConfig(
            agent_base_url="http://127.0.0.1:1234/v1",
            agent_api_key="local",
            agent_max_retries=0,
            agent_timeout_seconds=600.0,
            request_tag="vstar:0::direct::attempt_001",
            vlm_revision="cc594898137f460bfe9f0759e9844b3ce807cfb5",
        )
        kwargs = agent_mod._openai_client_kwargs(config)
        self.assertEqual(kwargs["base_url"], "http://127.0.0.1:1234/v1")
        self.assertEqual(kwargs["api_key"], "local")
        self.assertEqual(kwargs["max_retries"], 0)
        self.assertEqual(kwargs["timeout"], 600.0)
        self.assertEqual(
            kwargs["default_headers"],
            {"X-Aidan-Run-Tag": "vstar:0::direct::attempt_001"},
        )

    def test_public_config_never_persists_api_key(self):
        data = public_config_dict(OASConfig(agent_api_key="do-not-write-me"))
        self.assertEqual(data["agent_api_key"], "<redacted>")
        self.assertNotIn("do-not-write-me", repr(data))

    def test_model_settings_lock_generation_cap(self):
        settings = agent_mod._model_settings(OASConfig(agent_max_tokens=4096))
        self.assertEqual(settings.max_tokens, 4096)
        self.assertIs(settings.parallel_tool_calls, False)

    def test_local_detector_generation_is_greedy(self):
        self.assertEqual(
            _generation_kwargs(256),
            {"max_new_tokens": 256, "do_sample": False},
        )

    def test_detector_revision_is_forwarded_to_local_loader(self):
        captured = {}

        class FakeVLM:
            def release(self):
                pass

        class FakeResult:
            final_output = "A"
            new_items = []

        def fake_create_vlm(*args, **kwargs):
            captured.update(kwargs)
            return FakeVLM()

        original_create = agent_mod.create_vlm
        original_run = agent_mod.Runner.run_sync
        agent_mod.create_vlm = fake_create_vlm
        agent_mod.Runner.run_sync = staticmethod(lambda *args, **kwargs: FakeResult())
        try:
            with tempfile.TemporaryDirectory() as td:
                image_path = Path(td) / "image.png"
                Image.new("RGB", (4, 4)).save(image_path)
                agent_mod.run_oas(
                    str(image_path),
                    "Choose A.",
                    config=OASConfig(
                        vlm_backend="local",
                        vlm_revision="cc594898137f460bfe9f0759e9844b3ce807cfb5",
                        vlm_local_files_only=True,
                    ),
                )
        finally:
            agent_mod.create_vlm = original_create
            agent_mod.Runner.run_sync = original_run
        self.assertEqual(
            captured["revision"],
            "cc594898137f460bfe9f0759e9844b3ce807cfb5",
        )
        self.assertIs(captured["local_files_only"], True)

    def test_model_revisions_are_frozen(self):
        self.assertEqual(
            AGENT_REVISION,
            "9a00242fde07fcfd67247c70db923640c83fcd86",
        )
        self.assertEqual(
            DETECTOR_REVISION,
            "cc594898137f460bfe9f0759e9844b3ce807cfb5",
        )

    def test_sdk_converter_preserves_crop_but_redacts_tool_arguments(self):
        items = [
            {
                "type": "function_call",
                "name": "extract_roi",
                "arguments": '{"prompt":"zoom glove"}',
                "call_id": "call_1",
            },
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": [
                    {"type": "input_text", "text": "ROI image returned."},
                    {
                        "type": "input_image",
                        "image_url": "data:image/png;base64,YWJj",
                    },
                ],
            },
        ]
        data = SimpleNamespace(
            model_data=agent_mod.ModelInputData(
                input=items,
                instructions="instructions",
            )
        )
        filtered = agent_mod._roi_context_filter(
            data,
            redact_roi_tool_arguments=True,
        )
        with agent_mod._preserve_multimodal_tool_messages_for_custom_base_url(True):
            messages = agent_mod._ChatCmplConverter.items_to_messages(filtered.input)
        self.assertEqual(
            messages[0]["tool_calls"][0]["function"]["arguments"],
            "{}",
        )
        self.assertEqual(
            messages[1]["content"],
            [{"type": "text", "text": "ROI image returned."}],
        )
        self.assertEqual(messages[2]["role"], "user")
        self.assertEqual(messages[2]["content"][0]["type"], "image_url")
        self.assertNotIn("zoom glove", repr(messages))
