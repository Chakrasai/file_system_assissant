import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from llm_file_assistant import FileAssistant, TOOLS, create_client, format_api_error


def response(message):
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class FakeCompletions:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        return next(self.responses)


class LLMFileAssistantTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_runs_tool_call_then_returns_final_answer(self):
        tool_call = SimpleNamespace(
            id="call-1",
            function=SimpleNamespace(
                name="write_file",
                arguments=json.dumps({"filepath": "summaries/jane.txt", "content": "Python experience"}),
            ),
        )
        first_message = SimpleNamespace(content=None, tool_calls=[tool_call])
        final_message = SimpleNamespace(content="Created summaries/jane.txt.", tool_calls=None)
        completions = FakeCompletions([response(first_message), response(final_message)])
        client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        assistant = FileAssistant(root=self.root, client=client)

        result = assistant.run("Write a summary")

        self.assertEqual(result, "Created summaries/jane.txt.")
        self.assertEqual((self.root / "summaries" / "jane.txt").read_text(encoding="utf-8"), "Python experience")
        self.assertEqual(completions.requests[0]["tools"], TOOLS)

    def test_rejects_paths_outside_configured_root(self):
        outside = self.root.parent / "outside.txt"
        assistant = FileAssistant(root=self.root, client=object())

        result = assistant._execute_tool(
            "write_file",
            json.dumps({"filepath": str(outside), "content": "must not write"}),
        )

        self.assertFalse(result["success"])
        self.assertFalse(outside.exists())

    def test_write_tool_is_denied_when_writes_are_disabled(self):
        assistant = FileAssistant(root=self.root, client=object(), allow_writes=False)
        destination = self.root / "summary.txt"

        result = assistant._execute_tool(
            "write_file",
            json.dumps({"filepath": "summary.txt", "content": "Summary"}),
        )

        self.assertFalse(result["success"])
        self.assertIn("Writing is disabled", result["error"])
        self.assertFalse(destination.exists())

    def test_stops_after_configured_tool_round_limit(self):
        tool_call = SimpleNamespace(
            id="call-1",
            function=SimpleNamespace(name="list_files", arguments='{"directory":"."}'),
        )
        message = SimpleNamespace(content=None, tool_calls=[tool_call])
        completions = FakeCompletions([response(message)])
        client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        assistant = FileAssistant(root=self.root, client=client, max_tool_rounds=1)

        with self.assertRaisesRegex(RuntimeError, "did not finish"):
            assistant.run("List files")

    def test_create_client_uses_gemini_openai_compatible_endpoint(self):
        from unittest.mock import Mock, patch

        openai_module = SimpleNamespace(OpenAI=Mock(return_value="client"))
        with patch("llm_file_assistant.importlib.import_module", return_value=openai_module):
            client = create_client("gemini", "test-key-not-real")

        self.assertEqual(client, "client")
        openai_module.OpenAI.assert_called_once_with(
            api_key="test-key-not-real",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        )

    def test_api_503_error_suggests_retrying_or_changing_model(self):
        error = RuntimeError("temporary overload")
        error.status_code = 503

        message = format_api_error("gemini", error)

        self.assertIn("temporarily unavailable (HTTP 503)", message)
        self.assertIn("Retry in a few minutes", message)
        self.assertIn("--model", message)


if __name__ == "__main__":
    unittest.main()
