import subprocess
import sys
import unittest
from pathlib import Path


class PackageBoundaryTests(unittest.TestCase):
    def test_package_import_does_not_eagerly_import_agent_client(self):
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; import aidan_vision; "
                    "assert 'aidan_vision.agent' not in sys.modules; "
                    "assert callable(aidan_vision.oas)"
                ),
            ],
            capture_output=True,
            text=True,
            cwd=Path(__file__).resolve().parents[1],
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_gemma_server_loads_vision_before_cache_backed_text(self):
        server = Path(__file__).resolve().parents[1] / "gemma_server.py"
        source = server.read_text()
        self.assertLess(
            source.index("vision_model.load()"),
            source.index("text_model.load()"),
        )

    def test_gemma_server_enforces_the_serial_tool_call_policy(self):
        server = Path(__file__).resolve().parents[1] / "gemma_server.py"
        source = server.read_text()
        self.assertIn(
            "enforce_serial_tool_calls(tool_calls, req.parallel_tool_calls)",
            source,
        )
