import base64
import io
import itertools
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from aidan_vision.benchmarks import paper_audit as pa
from aidan_vision.benchmarks import paper_audit_analysis as paa
from aidan_vision.request_audit import RequestAuditWriter, load_audit_records, sanitize_request_payload
from aidan_vision.roi import crop_roi
from aidan_vision.vlm import ROIResult, box_to_pixels

GEMMA = {
    "name": "gemma",
    "model": "gemma-4-31b-it",
    "api": "chat_completions",
    "base_url": "http://127.0.0.1:1234/v1",
    "server_audit": True,
    "server_max_seq_len": 16384,
    "gpu_hours_cap": 70,
}
LUNA = {
    "name": "luna",
    "model": "gpt-6-luna",
    "api": "responses",
    "api_key_env": "OPENAI_API_KEY",
    "max_tokens_field": "max_output_tokens",
    "usd_per_mtok": {"input": 0.10, "output": 0.50},
    "usd_cap": 60,
}
GROUNDER = {"name": "qwen25", "backend": "local", "model": "Qwen/Qwen2.5-VL-7B-Instruct", "bbox_convention": "qwen25_absolute"}
SECOND_GROUNDER = {"name": "qwen3vl", "backend": "local", "model": "Qwen/Qwen3-VL-8B-Instruct", "bbox_convention": "relative_1000"}
MODELS = {"planners": [GEMMA, LUNA], "grounders": [GROUNDER, SECOND_GROUNDER], "visual_budget_contrast": ["gemma", "luna"]}


def _jpeg(size=(240, 160), color=(10, 40, 90)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="JPEG")
    return buffer.getvalue()


def zoom_records(n_choice=3, n_count=1) -> list[dict]:
    choice = [
        {
            "id": f"z{i}",
            "query": "What color is the cup?\nA. red\nB. blue\nC. green\nD. gray" + (f"\n\n{pa.OPTION_INSTRUCTION}" if i == 1 else ""),
            "response": "B",
            "bbox": [20.0, 20.0, 60.0, 50.0],
            "question_type": "mcq",
            "image": {"bytes": _jpeg((240 + 8 * i, 160))},
        }
        for i in range(n_choice)
    ]
    count = [
        {
            "id": f"c{i}",
            "query": "How many cups are visible?\n Please answer using Arabic numerals. ",
            "response": "3",
            "bbox": [0.0, 10.0, 250.0, 60.0],  # overruns the 240-px image edge
            "question_type": "blank",
            "image": {"bytes": _jpeg()},
        }
        for i in range(n_count)
    ]
    return choice + count


def tree_records(n=4) -> list[dict]:
    records = []
    for i in range(n):
        boxes = [[10.0, 10.0, 40.0, 40.0]] if i % 2 == 0 else [[10.0, 10.0, 40.0, 40.0], [100.0, 90.0, 140.0, 120.0]]
        records.append(
            {
                "index": i,
                "image": base64.b64encode(_jpeg((200 + 10 * i, 150))).decode(),
                "question": "Which object is closer to the camera?",
                "answer": "B",
                "multi-choice options": "A. The flag\nB. The tree",
                "category": "Reasoning/Ordering",
                "target_instances": json.dumps(boxes),
                **{k: None for k in "ABCDEFGHIJK"},
                "A": "The flag",
                "B": "The tree",
            }
        )
    records.append({**records[0], "index": 99, "category": "Perception/OCR"})
    return records


def make_items(root: Path) -> list[dict]:
    return pa.zoombench_items(zoom_records(), root / "images") + pa.treebench_items(tree_records(), root / "images")


def _answer_for(request: dict) -> str:
    question = request["messages"][1]["content"][0]["text"]
    return "3 cups" if "Arabic numerals" in question else "(B) blue"


class FakePlanner:
    """Answers deterministically; with an audit root it also plays gemma_server's audits."""

    def __init__(self, server_audit_root: Path | None = None, no_tool_call_for=frozenset()):
        self.writer = RequestAuditWriter(server_audit_root) if server_audit_root else None
        self.ids = itertools.count(1)
        self.no_tool_call_for = no_tool_call_for
        self.requests: list[tuple[str, dict]] = []

    def __call__(self, request: dict, run_tag: str) -> dict:
        self.requests.append((run_tag, request))
        sample_id = run_tag.split(":", 3)[3].split("::")[0]
        localizing = run_tag.endswith("::localize")
        calls = None
        if localizing and sample_id not in self.no_tool_call_for:
            arguments = json.dumps({"prompt": "the red object"})
            calls = [{"id": "c1", "type": "function", "function": {"name": pa.TOOL_NAME, "arguments": arguments}}]
        content = None if calls else _answer_for(request)
        if self.writer:
            request_id = next(self.ids)
            sent = {k: v for k, v in request.items() if k != "extra_body"} | request.get("extra_body", {})
            self.writer.write(request_id, run_tag, pa._strip_none(sent))
            self.writer.write_response(
                request_id,
                run_tag,
                {
                    "content_has_thought_marker": False,
                    "sampler": "categorical" if request.get("temperature") else "argmax",
                    "max_seq_len": 16384,
                },
            )
        usage = {"input_tokens": 4000, "output_tokens": 500}
        return {"content": content, "tool_calls": calls, "outcome": pa._outcome(content, calls, "stop", usage)}


class FakeEndToEnd:
    def __init__(self, server: FakePlanner | None = None):
        self.server = server

    def __call__(self, row, run_tag, detector, run_dir):
        detector.detect_roi(row["image_path"], "the red object", None)
        if self.server:
            for _ in range(pa.E2E_MAX_TURNS):
                self.server.writer.write(next(self.server.ids), run_tag, {"messages": []})
        return "3" if row["answer_format"] == "integer" else "B"


class FakeGrounder:
    def __init__(self, bbox=(20, 20, 50, 40), label="blue cup"):
        self.bbox = bbox
        self.label = label
        self.detect_calls = 0
        self.answer_calls = 0
        self.prompts: list[str] = []

    def detect_roi(self, image, prompt, extra_images=None):
        self.detect_calls += 1
        self.prompts.append(prompt)
        img = Image.open(image)
        return ROIResult(crop=crop_roi(img, self.bbox), bbox=self.bbox, label=self.label)

    def answer(self, image, question, system, max_new_tokens):
        self.answer_calls += 1
        return "3" if "Arabic numerals" in question else "A"


class ModelConfigTests(unittest.TestCase):
    def test_registered_models_validate(self):
        planners, grounders = pa.load_models(MODELS)
        self.assertEqual([p.name for p in planners], ["gemma", "luna"])
        self.assertEqual([g.bbox_convention for g in grounders], ["qwen25_absolute", "relative_1000"])

    def test_example_config_validates(self):
        example = json.loads((Path(__file__).parents[1] / "paper_audit_models.example.json").read_text())
        planners, grounders = pa.load_models(example)
        self.assertEqual([p.name for p in planners], ["gemma", "qwen38", "luna"])
        self.assertEqual([g.name for g in grounders], ["qwen25", "qwen3vl"])

    def test_invalid_configs_are_rejected(self):
        grounders = [GROUNDER]
        cases = [
            {"planners": [{**LUNA, "base_url": "http://x"}], "grounders": grounders},
            {"planners": [{**GEMMA, "gpu_hours_cap": None}], "grounders": grounders},
            {"planners": [{**LUNA, "usd_cap": None}], "grounders": grounders},
            {"planners": [GEMMA, GEMMA], "grounders": grounders},
            {"planners": [GEMMA], "grounders": [{**GROUNDER, "backend": "openai_compatible", "base_url": "http://x"}]},
            {"planners": [GEMMA], "grounders": [GROUNDER, GROUNDER]},
            {"planners": [GEMMA], "grounders": []},
            {"planners": [{**GEMMA, "name": "a@b"}], "grounders": grounders},
            {"planners": [GEMMA, LUNA], "grounders": grounders, "visual_budget_contrast": ["gemma", "qwen38"]},
        ]
        for config in cases:
            with self.assertRaises(ValueError, msg=config):
                pa.load_models(config)
        with self.assertRaises(TypeError):
            pa.load_models({"planners": [{**GEMMA, "temperature": 1}], "grounders": grounders})

    def test_cost_and_reserve(self):
        luna = pa.PlannerSpec(**LUNA)
        self.assertAlmostEqual(luna.cost_usd({"input_tokens": 1_000_000, "output_tokens": 1_000_000}), 0.60)
        self.assertAlmostEqual(luna.reserve_usd(2), 2 * (50_000 * 0.10 + 8192 * 0.50) / 1e6)
        self.assertEqual(pa.PlannerSpec(**GEMMA).cost_usd({"input_tokens": 10}), 0.0)


class EndToEndConfigTests(unittest.TestCase):
    def test_run_oas_config_per_planner_api(self):
        captured = {}

        def fake_run_oas(image_path, question, config, vlm=None, run_dir=None):
            captured[config.agent_model] = config
            return "B"

        row = {"image_path": "x.png", "question": "q"}
        with mock.patch("aidan_vision.agent.run_oas", fake_run_oas):
            for spec in (GEMMA, LUNA):
                self.assertEqual(pa.run_oas_end_to_end(pa.PlannerSpec(**spec))(row, "tag", None, Path("d")), "B")
        gemma, luna = captured["gemma-4-31b-it"], captured["gpt-6-luna"]
        self.assertEqual((gemma.agent_base_url, gemma.agent_api_key), (GEMMA["base_url"], "local"))
        self.assertEqual((luna.agent_base_url, luna.agent_api_key), (None, None))  # SDK default: Responses API
        for config in (gemma, luna):
            self.assertEqual(
                (config.single_pass, config.roi_output_mode, config.max_roi_calls, config.max_turns, config.agent_max_tokens),
                (True, "crop_only", 1, pa.E2E_MAX_TURNS, pa.PLANNER_MAX_TOKENS),
            )
            self.assertEqual(config.reasoning, {"effort": "medium", "summary": "auto"})


class GrounderConventionTests(unittest.TestCase):
    def test_box_conventions(self):
        image = Image.new("RGB", (2000, 1000))
        self.assertEqual(box_to_pixels(image, (100, 200, 500, 1000), "relative_1000"), (200, 200, 1000, 1000))
        self.assertEqual(box_to_pixels(image, (1, 2, 3, 4), "absolute"), (1, 2, 3, 4))
        with self.assertRaises(ValueError):
            box_to_pixels(image, (1, 2, 3, 4), "qwen25_absolute")


class ScoringTests(unittest.TestCase):
    choice = {"answer_format": "option", "answer": "B", "option_texts": {"A": "red", "B": "light blue", "C": "x", "D": "y"}}
    count = {"answer_format": "integer", "answer": "14", "option_texts": {}}

    def test_leading_option_restricted_to_item_letters(self):
        self.assertEqual(pa.parse_answer("(B) light blue", self.choice), "B")
        self.assertEqual(pa.parse_answer("b.", self.choice), "B")
        self.assertIsNone(pa.parse_answer("I think it is B", self.choice))
        self.assertIsNone(pa.parse_answer("<think>B", self.choice))
        eleven = {**self.choice, "option_texts": {k: k for k in "ABCDEFGHIJK"}}
        self.assertEqual(pa.parse_answer("K", eleven), "K")

    def test_leading_integer(self):
        self.assertEqual(pa.parse_answer("14", self.count), "14")
        self.assertEqual(pa.parse_answer("014 rows", self.count), "14")
        self.assertIsNone(pa.parse_answer("fourteen", self.count))
        self.assertIsNone(pa.parse_answer("1,400", self.count))
        self.assertTrue(pa.score("14.", self.count)["correct"])

    def test_majority_vote_ties_go_to_first_sample(self):
        self.assertEqual(pa.majority_vote(["A", "B", "B"]), "B")
        self.assertEqual(pa.majority_vote(["A", "B", None]), "A")
        self.assertEqual(pa.majority_vote([None, "C", "B"]), "C")
        self.assertIsNone(pa.majority_vote([None, None, None]))

    def test_label_leakage(self):
        self.assertTrue(pa.label_leaks_gold("Light Blue glove", self.choice))
        self.assertFalse(pa.label_leaks_gold("glove", self.choice))
        self.assertTrue(pa.label_leaks_gold("14 windows", self.count))
        self.assertFalse(pa.label_leaks_gold("140 windows", self.count))


class ItemTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_loaders_build_registered_items(self):
        items = make_items(self.root)
        zoom = [i for i in items if i["benchmark"] == "zoombench"]
        tree = [i for i in items if i["benchmark"] == "treebench"]
        self.assertEqual(len(zoom), 4)
        self.assertEqual(len(tree), 4)  # the OCR item is excluded
        counting = zoom[-1]
        self.assertEqual((counting["answer_format"], counting["answer"], counting["stratum"]), ("integer", "3", "counting"))
        self.assertEqual(zoom[0]["option_texts"]["B"], "blue")
        self.assertEqual(tree[0]["question"], "Which object is closer to the camera? Options:\nA. The flag\nB. The tree\n" + pa.OPTION_INSTRUCTION)
        self.assertTrue(zoom[0]["question"].endswith("D. gray\n" + pa.OPTION_INSTRUCTION))
        self.assertEqual(zoom[1]["question"].count(pa.OPTION_INSTRUCTION), 1)  # already present: not repeated
        self.assertNotIn(pa.OPTION_INSTRUCTION, counting["question"])
        self.assertEqual([t["stratum"] for t in tree], ["single_box", "multi_box"] * 2)
        self.assertEqual(zoom[0]["image_media_type"], "image/jpeg")
        self.assertEqual(pa.gt_box(counting), (0, 10, 240, 60))
        self.assertEqual(pa.gt_box(tree[1]), (10, 10, 140, 120))

    def test_treebench_options_follow_the_displayed_text(self):
        shifted = {"multi-choice options": "A. standing B. lying \nC. running\nD. sitting", "A": "standing B. lying", "B": "running", "C": "sitting"}
        self.assertEqual(pa.treebench_options(shifted), {"A": "standing", "B": "lying", "C": "running", "D": "sitting"})
        unmarked = {"multi-choice options": "A Cast iron\nB Copper", "A": "A Cast iron", "B": "B Copper"}
        self.assertEqual(pa.treebench_options(unmarked), {"A": "A Cast iron", "B": "B Copper"})

    def test_invalid_zoombench_item_is_excluded(self):
        records = zoom_records()
        records[0]["id"] = next(iter(pa.ZOOMBENCH_INVALID_IDS))
        self.assertNotIn("zoombench:0", [i["sample_id"] for i in pa.zoombench_items(records, self.root / "images")])

    def test_smoke_and_subset_selection(self):
        items = make_items(self.root)
        self.assertEqual(pa.smoke_ids(items), ["zoombench:2", "treebench:3", "zoombench:3"])
        subset = pa.subset_ids(items)
        self.assertEqual(subset, pa.subset_ids(items))
        self.assertEqual(sum(s.startswith("zoombench") for s in subset), 1)
        self.assertEqual(sum(s.startswith("treebench") for s in subset), 1)

    def test_planned_caps(self):
        caps = pa.planned_caps(1182, 296, 3, *pa.load_models(MODELS))
        gemma = caps["planners"]["gemma"]
        self.assertEqual(gemma["planner_calls"], math_ceil((1182 * 14 + 299 * 3 + 3 * 14 + 1185 * 4) * 1.01))
        self.assertEqual(gemma["grounder_calls"], math_ceil((1182 + 296 + 6 + 1185) * 1.01))
        self.assertEqual((caps["planners"]["luna"]["usd"], gemma["gpu_hours"]), (60, 70))
        self.assertEqual(caps["grounder_alone_calls"], {"qwen25": 1197, "qwen3vl": 1197})


def math_ceil(x: float) -> int:
    import math

    return math.ceil(x)


class GeometryTests(unittest.TestCase):
    def test_zoomed_tiles_cover_the_grid_through_crop_roi(self):
        image = Image.new("RGB", (200, 100), "red")
        image.paste(Image.new("RGB", (100, 50), "blue"), (100, 50))
        self.assertEqual(pa.tile_boxes((201, 100)), [(0, 0, 100, 50), (100, 0, 201, 50), (0, 50, 100, 100), (100, 50, 201, 100)])
        tiles = pa.zoomed_tiles(image)
        self.assertEqual(len(tiles), 4)
        self.assertEqual([t.size for t in tiles], [crop_roi(image, b).size for b in pa.tile_boxes(image.size)])
        self.assertEqual(tiles[3].getpixel((tiles[3].width // 2, tiles[3].height // 2)), (0, 0, 255))
        self.assertEqual(tiles[0].getpixel((tiles[0].width // 2, tiles[0].height // 2)), (255, 0, 0))


class RequestTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.row = make_items(self.root)[0]
        self.gemma = pa.PlannerSpec(**GEMMA)
        self.luna = pa.PlannerSpec(**LUNA)

    def _image(self, name, color):
        path = self.root / f"{name}.png"
        Image.new("RGB", (64, 64), color).save(path)
        return path

    def test_image_replays_differ_only_in_evidence(self):
        first = pa.replay_request(self.gemma, self.row, "{}", pa.TOOL_TEXT, [self._image("a", "red")])
        second = pa.replay_request(self.gemma, self.row, "{}", pa.TOOL_TEXT, [self._image("b", "blue")])
        self.assertEqual(first["messages"][:-1], second["messages"][:-1])
        self.assertNotEqual(first["messages"][-1], second["messages"][-1])
        self.assertEqual(first["max_tokens"], 8192)
        self.assertIs(first["parallel_tool_calls"], False)
        self.assertTrue(first["messages"][1]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))

    def test_text_conditions(self):
        scaffold = pa.replay_request(self.gemma, self.row, '{"prompt": "the cup"}', pa.SKIPPED_TEXT, [])
        self.assertEqual(len(scaffold["messages"]), 4)
        self.assertEqual(scaffold["messages"][2]["tool_calls"][0]["function"]["arguments"], '{"prompt": "the cup"}')
        self.assertEqual(scaffold["messages"][3]["content"], [{"type": "text", "text": "[Image output skipped]"}])

    def test_self_consistency_samples_and_direct(self):
        direct = pa.direct_request(self.gemma, self.row)
        sample = pa.direct_request(self.gemma, self.row, 2)
        self.assertNotIn("tools", direct)
        self.assertNotIn("temperature", direct)
        self.assertEqual((sample["temperature"], sample["seed"]), (0.7, pa.SC_SEED + 2))

    def test_request_errors_catch_swapped_evidence(self):
        images = [self._image("a", "red"), self._image("b", "blue")]
        shas = [pa.sha256_file(i) for i in images]
        self.row["image_sha256"] = pa.sha256_file(Path(self.row["image_path"]))
        request = pa.replay_request(self.gemma, self.row, "{}", pa.TOOL_TEXT, images)
        self.assertEqual(len(request["messages"][-1]["content"]), 2)
        self.assertEqual(pa.request_errors(request, self.row, shas), [])
        for wrong in (shas[::-1], shas[:1]):
            self.assertIn("evidence images differ from the locked replay images", pa.request_errors(request, self.row, wrong))

    def test_payload_mismatch_ignores_dropped_nones_only(self):
        request = pa.replay_request(self.gemma, self.row, "{}", pa.TOOL_TEXT, [])
        received = pa._strip_none(sanitize_request_payload(request))
        self.assertEqual(pa.payload_mismatches(received, request), [])
        received["messages"][3]["content"][0]["text"] = "Detector label: cup."
        self.assertEqual(pa.payload_mismatches(received, request), ["server received a different 'messages'"])

    def test_responses_translation(self):
        request = pa.replay_request(self.luna, self.row, '{"prompt": "cup"}', pa.TOOL_TEXT, [self._image("a", "red")])
        body = pa.responses_request(request)
        self.assertEqual(body["instructions"], pa.SINGLE_PASS_PROMPT)
        self.assertEqual([i.get("type", i.get("role")) for i in body["input"]], ["user", "function_call", "function_call_output", "user"])
        self.assertEqual(body["input"][1]["arguments"], '{"prompt": "cup"}')
        self.assertEqual(body["input"][2]["output"], pa.TOOL_TEXT)
        self.assertEqual(body["input"][3]["content"][0]["type"], "input_image")
        self.assertEqual(body["tools"][0]["name"], pa.TOOL_NAME)
        self.assertEqual((body["max_output_tokens"], body["reasoning"]), (8192, {"effort": "medium"}))
        self.assertNotIn("seed", pa.responses_request(pa.direct_request(self.luna, self.row, 0)))

    def test_luna_sampling_and_image_limits(self):
        luna = pa.PlannerSpec(**{**LUNA, "supports_temperature": False, "max_image_patches": 30000})
        sample = pa.direct_request(luna, self.row, 1)
        self.assertNotIn("temperature", sample)
        self.assertNotIn("seed", sample)
        big = self.root / "big.png"
        Image.new("RGB", (12500, 5000), "red").save(big)
        body = pa.responses_request(pa.replay_request(luna, self.row, "{}", pa.TOOL_TEXT, [big]), luna.max_image_patches)
        self.assertEqual(body["resized_images"], 1)  # the 240x160 base image is untouched
        url = body["input"][-1]["content"][0]["image_url"]
        width, height = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).size
        self.assertLessEqual(-(-width // 32) * -(-height // 32), 30000)
        self.assertAlmostEqual(width / height, 2.5, places=2)
        self.assertEqual(pa.responses_request(pa.direct_request(luna, self.row))["resized_images"], 0)

    def test_response_parsing(self):
        message = pa.responses_message(
            {
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "output": [{"type": "reasoning"}, {"type": "message", "content": [{"type": "output_text", "text": "B"}]}],
                "usage": {"input_tokens": 10, "output_tokens": 20},
            }
        )
        self.assertEqual((message["content"], message["outcome"]["finish_reason"]), ("B", "length"))
        call = pa.responses_message(
            {"status": "completed", "output": [{"type": "function_call", "call_id": "x", "name": "f", "arguments": "{}"}]}
        )
        self.assertEqual(call["tool_calls"][0]["function"], {"name": "f", "arguments": "{}"})
        chat = pa.chat_completion_message(
            {"choices": [{"message": {"content": "<|channel>B", "tool_calls": None}, "finish_reason": "stop"}], "usage": None}
        )
        self.assertTrue(chat["outcome"]["content_has_thought_marker"])


class EndToEndTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        self.lock_dir = root / "lock"
        self.out = root / "run"
        self.digest = pa.write_lock(self.lock_dir, make_items(root), MODELS, {"zoombench": "z", "treebench": "t"})
        patcher = mock.patch.object(pa, "_provenance", lambda argv: {})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.grounder = FakeGrounder()
        self.second_grounder = FakeGrounder(bbox=(100, 60, 160, 120), label="cup")
        self.gemma = FakePlanner(self.out / "request_audit")
        self.luna = FakePlanner()

    def _main(self, command, *flags, chats=None, vram=None):
        argv = [command, "--lock-dir", str(self.lock_dir), "--lock-digest", self.digest, "--output-dir", str(self.out), *flags]
        chats = chats or {"gemma": self.gemma, "luna": self.luna}
        return pa.main(
            argv,
            chats=chats,
            detector_factories={"qwen25": lambda: self.grounder, "qwen3vl": lambda: self.second_grounder},
            end_to_end={"gemma": FakeEndToEnd(chats["gemma"]), "luna": FakeEndToEnd()},
            vram_reader=lambda: vram or [{"index": 0, "used_mib": 1000, "total_mib": 32000}],
        )

    def _run(self, *flags, **kwargs):
        return self._main("run", *flags, **kwargs)

    def _smoke(self, **kwargs):
        for flags in (("--planner", "gemma"), ("--planner", "luna"), ("--grounder-alone",)):
            self.assertEqual(self._run("--smoke", *flags, **kwargs), 0)
        return self._main("gate")

    def _analyze(self):
        return self._main("analyze")

    def test_dry_run_makes_no_model_calls(self):
        chat = mock.Mock()
        self.assertEqual(self._run("--smoke", "--planner", "gemma", "--dry-run", chats={"gemma": chat, "luna": chat}), 0)
        chat.assert_not_called()

    def test_full_run_requires_passing_smoke_gate(self):
        with self.assertRaises(SystemExit):
            self._run("--planner", "gemma")
        self.assertEqual(self._main("gate"), 1)  # no smoke runs yet

    def test_further_grounder_needs_the_primary_localizations(self):
        with self.assertRaises(RuntimeError):
            self._run("--smoke", "--planner", "gemma", "--grounder", "qwen3vl")

    def test_smoke_then_full_run_produces_registered_analysis(self):
        self.assertEqual(self._smoke(), 0)
        gate = json.loads((self.out / "smoke_gate.json").read_text())
        self.assertTrue(gate["passed"], gate["errors"])
        self.assertEqual(set(gate["vram"]), {"gemma", "gemma@qwen3vl", "luna", "luna@qwen3vl"})
        self.assertEqual(self._analyze(), 1)  # nothing in the main phase yet

        for flags in (("--planner", "gemma"), ("--planner", "luna"), ("--grounder-alone",)):
            self.assertEqual(self._run(*flags), 0)
        self.assertEqual(self._analyze(), 0)
        analysis = json.loads((self.out / "analysis.json").read_text())
        self.assertEqual(
            set(analysis["cells"]),
            {f"{p}/{b}/{g}" for p in ("gemma", "luna") for b in ("zoombench", "treebench") for g in ("qwen25", "qwen3vl")},
        )
        tree = analysis["cells"]["gemma/treebench/qwen25"]
        self.assertEqual(set(tree["decisions"]), {"H7", "H8", "H9", "H10", "H11", "H12"})
        self.assertEqual(tree["summaries"][paa.SELECTED]["accuracy"], 1.0)
        self.assertEqual(tree["summaries"][paa.GROUNDER]["accuracy"], 0.0)
        self.assertEqual(analysis["H13"]["decision"], "falsified")  # identical fake planners: DiD 0, CI [0, 0]
        self.assertEqual(analysis["H13"]["estimand"]["n_items"], 4)
        # The second grounder's cell takes its label covariate from its own localization.
        self.assertEqual(analysis["cells"]["gemma/zoombench/qwen3vl"]["descriptive"]["label_leakage_rate"], 0.0)
        self.assertGreater(analysis["cells"]["gemma/zoombench/qwen25"]["descriptive"]["label_leakage_rate"], 0.0)

        n_items, n_subset, n_smoke, n_grounded = 8, 2, 3, len(paa.GROUNDED_CONDITIONS)
        expected = (
            n_items * pa.ITEM_CALLS
            + (n_subset + n_smoke) * pa.SUBSET_ITEM_CALLS
            + n_smoke * pa.ITEM_CALLS
            + (n_items + n_smoke) * n_grounded
        )
        totals = pa.planner_totals(self.out, "luna")
        self.assertEqual(totals["planner_calls"], expected)
        self.assertEqual(totals["grounder_calls"], n_items + n_subset + 2 * n_smoke + n_items + n_smoke)
        self.assertGreater(totals["usd"], 0)
        self.assertEqual(pa.planner_totals(self.out, "gemma")["usd"], 0)
        self.assertEqual((self.grounder.answer_calls, self.second_grounder.answer_calls), (n_items + n_smoke,) * 2)
        # The second grounder grounds the planner's saved query; the planner is not asked again.
        self.assertEqual(set(self.second_grounder.prompts), {"the red object"})
        self.assertFalse(any(tag.endswith("::localize") and "@" in tag for tag, _ in self.luna.requests))

        # The scaffold condition carries the planner's query and the skipped-image text, no image.
        tag = "paper:main:gemma:zoombench:0::scaffold_only"
        (payload,) = [r["payload"] for r in load_audit_records(self.out / "request_audit", tag)]
        self.assertEqual(payload["messages"][2]["tool_calls"][0]["function"]["arguments"], json.dumps({"prompt": "the red object"}))
        self.assertEqual(payload["messages"][3]["content"], [{"type": "text", "text": pa.SKIPPED_TEXT}])
        # Four zoomed tiles arrive in one tool return.
        (tiles,) = [r["payload"] for r in load_audit_records(self.out / "request_audit", "paper:main:gemma:zoombench:0::zoomed_tiles")]
        self.assertEqual(len(tiles["messages"][-1]["content"]), 4)
        label = json.loads((self.out / "main/gemma@qwen3vl/results/zoombench_0/label_only.json").read_text())
        self.assertEqual((label["outcomes"][0]["server"]["sampler"], label["grounder"]), ("argmax", "qwen3vl"))
        self.assertFalse((self.out / "main/gemma@qwen3vl/results/zoombench_0/full_image.json").exists())
        sc = json.loads((self.out / "main/luna/results/zoombench_0/direct_sc3.json").read_text())
        self.assertEqual((sc["planner_calls"], sc["parsed_label"], sc["correct"]), (3, "B", True))

    def test_smoke_gate_flags_greedy_self_consistency_and_low_vram(self):
        class GreedyServer(FakePlanner):
            def __call__(self, request, run_tag):
                return super().__call__({k: v for k, v in request.items() if k not in ("temperature", "seed")}, run_tag)

        greedy = GreedyServer(self.out / "request_audit")
        vram = [{"index": 0, "used_mib": 31900, "total_mib": 32000}]
        self.assertEqual(self._smoke(chats={"gemma": greedy, "luna": self.luna}, vram=vram), 1)
        errors = json.loads((self.out / "smoke_gate.json").read_text())["errors"]
        self.assertTrue(any("server received a different 'temperature'" in e for e in errors), errors)
        self.assertTrue(any("VRAM headroom" in e for e in errors), errors)

    def test_failed_localization_scores_replays_incorrect_and_still_runs_direct(self):
        self.assertEqual(self._smoke(), 0)
        server = FakePlanner(self.out / "request_audit", no_tool_call_for=frozenset({"zoombench:1"}))
        server.ids = itertools.count(10_000)
        self.assertEqual(self._run("--planner", "gemma", chats={"gemma": server, "luna": self.luna}), 0)
        results = self.out / "main" / "gemma" / "results" / "zoombench_1"
        for condition in paa.REPLAY_CONDITIONS:
            record = json.loads((results / f"{condition}.json").read_text())
            self.assertEqual((record["failure"], record["correct"], record["planner_calls"]), ("replay_unavailable", False, 0))
        self.assertTrue(json.loads((results / f"{paa.DIRECT}.json").read_text())["correct"])
        # With no planner query, the second grounder has nothing to ground: ITT failure, no grounder call.
        second = json.loads((self.out / "main/gemma@qwen3vl/localization/zoombench_1.json").read_text())
        self.assertEqual((second["state"], second["grounder_calls"]), ("error", 0))
        for condition in paa.GROUNDED_CONDITIONS:
            record = json.loads((self.out / f"main/gemma@qwen3vl/results/zoombench_1/{condition}.json").read_text())
            self.assertEqual(record["failure"], "replay_unavailable")

    def test_dollar_cap_stops_before_overspending(self):
        self.assertEqual(self._smoke(), 0)
        plan = json.loads((self.lock_dir / "plan.json").read_text())
        spent = pa.planner_totals(self.out, "luna")["usd"]
        lock = pa.load_lock(self.lock_dir, self.digest)
        lock.plan["caps"]["planners"]["luna"]["usd"] = spent + pa.PlannerSpec(**LUNA).reserve_usd(1) / 2
        runner = pa.PlannerRunner(lock, self.out, pa.MAIN, lock.planners["luna"], "qwen25", self.luna, lambda: self.grounder, FakeEndToEnd())
        with self.assertRaises(pa.CapReached):
            runner.execute([r for r in lock.manifest])
        self.assertEqual(plan["caps"]["planners"]["luna"]["usd"], 60)
        self.assertEqual(pa.planner_totals(self.out, "luna")["usd"], spent)


SUPPORT = {"difference": 0.10, "ci95": [0.05, 0.15], "p_holm": 0.001}
EQUIVALENT = {"difference": 0.01, "ci95": [-0.03, 0.05], "p_holm": 0.8}
UNCLEAR = {"difference": 0.04, "ci95": [-0.01, 0.09], "p_holm": 0.2}


def _families(**overrides):
    families = {
        "H7": [SUPPORT, SUPPORT, SUPPORT],
        "H8": [EQUIVALENT, SUPPORT],
        "H9": [SUPPORT, None],
        "H10": [SUPPORT],
        "H11": [SUPPORT],
    }
    return {**families, **overrides}


class DecisionRuleTests(unittest.TestCase):
    did_positive = {"ci95": [0.02, 0.3]}

    def test_all_supported(self):
        verdicts = paa.decide(_families(), EQUIVALENT, self.did_positive)
        self.assertEqual(set(verdicts.values()), {"supported"})

    def test_h8_falsified_when_scaffold_recovers_gain_or_matches_selected(self):
        self.assertEqual(paa.decide(_families(H8=[SUPPORT, UNCLEAR]), None, None)["H8"], "falsified")
        self.assertEqual(paa.decide(_families(H8=[UNCLEAR, EQUIVALENT]), None, None)["H8"], "falsified")
        self.assertEqual(paa.decide(_families(H8=[UNCLEAR, UNCLEAR]), None, None)["H8"], "inconclusive")

    def test_h9_falsified_when_label_matches_direct_in_leakage_stratum(self):
        self.assertEqual(paa.decide(_families(H9=[EQUIVALENT, None]), None, None)["H9"], "falsified")
        self.assertEqual(paa.decide(_families(H9=[SUPPORT, None]), UNCLEAR, None)["H9"], "inconclusive")
        self.assertEqual(paa.decide(_families(H9=[None, None]), None, None)["H9"], "inconclusive")

    def test_h11_needs_the_iou_concentration_clause(self):
        self.assertEqual(paa.decide(_families(), None, None)["H11"], "inconclusive")
        self.assertEqual(paa.decide(_families(), None, {"ci95": [-0.1, 0.3]})["H11"], "inconclusive")
        self.assertEqual(paa.decide(_families(H11=[EQUIVALENT]), None, self.did_positive)["H11"], "falsified")

    def test_h13_rule(self):
        def did(estimate, low, high):
            return {"difference_in_differences": estimate, "ci95": [low, high]}

        self.assertEqual(paa.decide_h13(did(0.08, 0.02, 0.14)), "supported")
        self.assertEqual(paa.decide_h13(did(0.04, 0.01, 0.07)), "inconclusive")  # positive but under 5 points
        self.assertEqual(paa.decide_h13(did(0.01, -0.04, 0.06)), "falsified")  # equivalent
        self.assertEqual(paa.decide_h13(did(-0.06, -0.10, -0.02)), "falsified")  # reversed
        self.assertEqual(paa.decide_h13(did(0.06, -0.01, 0.13)), "inconclusive")
        self.assertEqual(paa.decide_h13(None), "inconclusive")

    def test_cross_planner_did_pairs_items_across_planners(self):
        # Planner a gains on both items from selected over full; planner b gains on neither.
        rows = [
            {"planner": p, "sample_id": s, "condition": c, "correct": p == "a" and c == paa.SELECTED}
            for p in ("a", "b")
            for s in ("s1", "s2")
            for c in (paa.SELECTED, paa.FULL)
        ] + [{"planner": "a", "sample_id": "s3", "condition": paa.SELECTED, "correct": True}]
        did = paa.cross_planner_did(rows, ("a", "b"), paa.SELECTED, paa.FULL, 1)
        self.assertEqual((did["n_items"], did["difference_in_differences"], did["ci95"]), (2, 1.0, [1.0, 1.0]))
        self.assertIsNone(paa.cross_planner_did(rows, ("a", "c"), paa.SELECTED, paa.FULL, 1))

    def test_did_is_none_without_both_strata(self):
        rows = [{"sample_id": "a", "condition": c, "correct": True, "stratum": "x"} for c in (paa.ORACLE, paa.SELECTED)]
        self.assertIsNone(paa.difference_in_differences(rows, paa.ORACLE, paa.SELECTED, ("x", "y"), 1))


class AnalysisTests(unittest.TestCase):
    def test_label_family_without_leaking_items_is_skipped_not_crashed(self):
        rows = [
            {"sample_id": f"s{i}", "condition": c, "correct": c != paa.DIRECT, "parse_ok": True, "label_leaks_gold": False,
             "answer_format": "option", "stratum": "multiple_choice"}
            for i in range(20)
            for c in (*paa.CORE_CONDITIONS, paa.GROUNDER)
        ]
        cell = paa.analyze_cell(rows, 1)
        self.assertIsNone(cell["families"]["H9"][0])
        self.assertEqual(cell["decisions"]["H9"], "inconclusive")
        # All replays tie at 1.0: zero difference with CI [0, 0] meets the registered falsification rule.
        self.assertEqual(cell["decisions"]["H7"], "falsified")


if __name__ == "__main__":
    unittest.main()
