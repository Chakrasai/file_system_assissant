import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

import web_app


class WebAppTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(web_app.app)
        self.temp_dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_homepage_serves_browser_chat(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn("Resume File Assistant", response.text)
        self.assertIn("/api/chat", response.text)

    def test_chat_requires_selected_provider_api_key(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
            response = self.client.post("/api/chat", json={"query": "Find Python resumes"})

        self.assertEqual(response.status_code, 400)
        self.assertIn("GEMINI_API_KEY", response.json()["detail"])

    def test_chat_runs_assistant_with_configured_root_and_write_setting(self):
        root = Path(self.temp_dir.name)
        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "test-key-not-real"}),
            patch("web_app.create_client", return_value="client"),
            patch("web_app.FileAssistant") as assistant_class,
        ):
            assistant_class.return_value.run.return_value = "Found two resumes."
            response = self.client.post(
                "/api/chat",
                json={
                    "query": "Find Python resumes",
                    "provider": "gemini",
                    "root": str(root),
                    "allow_writes": True,
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"answer": "Found two resumes."})
        assistant_class.assert_called_once_with(
            root=root,
            client="client",
            model="gemini-4-hydrogen",
            allow_writes=True,
        )

    def test_chat_rejects_unsupported_provider(self):
        response = self.client.post(
            "/api/chat",
            json={"query": "Find Python resumes", "provider": "other"},
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("Provider must be gemini or openai", response.json()["detail"])

    def test_read_all_resumes_returns_each_supported_file_without_api_key(self):
        root = Path(self.temp_dir.name)
        (root / "ava.txt").write_text("Python engineer", encoding="utf-8")
        (root / "notes.csv").write_text("not a resume", encoding="utf-8")
        (root / "noah.txt").write_text("Data analyst", encoding="utf-8")

        response = self.client.post(
            "/api/chat",
            json={"query": "Read all resumes in the resumes folder", "root": str(root)},
        )

        self.assertEqual(response.status_code, 200)
        answer = response.json()["answer"]
        self.assertIn("Read 2 resume(s)", answer)
        self.assertIn("--- ava.txt ---\nPython engineer", answer)
        self.assertIn("--- noah.txt ---\nData analyst", answer)
        self.assertNotIn("notes.csv", answer)

    def test_search_resumes_returns_matching_file_and_context_without_api_key(self):
        root = Path(self.temp_dir.name)
        (root / "ava.txt").write_text("Python experience building APIs.", encoding="utf-8")
        (root / "noah.txt").write_text("Experienced analyst using SQL.", encoding="utf-8")

        response = self.client.post(
            "/api/chat",
            json={
                "query": "Find resumes mentioning Python experience",
                "root": str(root),
            },
        )

        self.assertEqual(response.status_code, 200)
        answer = response.json()["answer"]
        self.assertIn("Found 'Python' in 1 resume(s)", answer)
        self.assertIn("ava.txt", answer)
        self.assertIn("Python experience building APIs", answer)
        self.assertNotIn("noah.txt", answer)

    def test_summary_request_saves_summary_when_writes_are_enabled(self):
        root = Path(self.temp_dir.name)
        (root / "resume_john_doe.txt").write_text("John Doe, Python engineer.", encoding="utf-8")
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **kwargs: SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content="Python engineer with API experience."))]
                    )
                )
            )
        )
        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "test-key-not-real"}),
            patch("web_app.create_client", return_value=client),
        ):
            response = self.client.post(
                "/api/chat",
                json={
                    "query": "Create a summary file for resume_john_doe.txt",
                    "root": str(root),
                    "allow_writes": True,
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn("Summary saved to summary_resume_john_doe.txt", response.json()["answer"])
        self.assertEqual(
            (root / "summary_resume_john_doe.txt").read_text(encoding="utf-8"),
            "Python engineer with API experience.",
        )

    def test_summary_request_reports_missing_resume(self):
        root = Path(self.temp_dir.name)
        (root / "resume_01_ava_patel.txt").write_text("Ava Patel", encoding="utf-8")

        response = self.client.post(
            "/api/chat",
            json={
                "query": "Create a summary file for resume_john_doe.pdf",
                "root": str(root),
                "allow_writes": True,
            },
        )

        self.assertEqual(response.status_code, 404)
        self.assertIn("resume_john_doe.pdf", response.json()["detail"])
        self.assertIn("resume_01_ava_patel.txt", response.json()["detail"])

    def test_summary_request_requires_file_writes_to_be_enabled(self):
        root = Path(self.temp_dir.name)
        (root / "resume_john_doe.txt").write_text("John Doe", encoding="utf-8")

        response = self.client.post(
            "/api/chat",
            json={
                "query": "Create a summary file for resume_john_doe.txt",
                "root": str(root),
            },
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("Enable 'Allow creating or overwriting files'", response.json()["detail"])


if __name__ == "__main__":
    unittest.main()
