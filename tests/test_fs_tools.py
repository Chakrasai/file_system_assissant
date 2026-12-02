import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import fs_tools


class FileSystemToolsTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_read_file_returns_text_and_metadata(self):
        file_path = self.directory / "resume.txt"
        file_path.write_text("Ada Lovelace", encoding="utf-8")

        result = fs_tools.read_file(str(file_path))

        self.assertTrue(result["success"])
        self.assertEqual(result["content"], "Ada Lovelace")
        self.assertEqual(result["metadata"]["name"], "resume.txt")
        self.assertEqual(result["metadata"]["size_bytes"], len("Ada Lovelace"))

    def test_read_docx_extracts_paragraph_text(self):
        file_path = self.directory / "resume.docx"
        document_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body><w:p><w:r><w:t>Grace Hopper</w:t></w:r></w:p></w:body></w:document>"
        )
        with zipfile.ZipFile(file_path, "w") as document:
            document.writestr("word/document.xml", document_xml)

        result = fs_tools.read_file(str(file_path))

        self.assertTrue(result["success"])
        self.assertEqual(result["content"], "Grace Hopper")

    def test_read_pdf_joins_extracted_page_text(self):
        file_path = self.directory / "resume.pdf"
        file_path.write_bytes(b"stub")
        pages = [unittest.mock.Mock(), unittest.mock.Mock()]
        pages[0].extract_text.return_value = "First page"
        pages[1].extract_text.return_value = None
        reader = unittest.mock.Mock(pages=pages)
        with patch("pypdf.PdfReader", return_value=reader):
            result = fs_tools.read_file(str(file_path))

        self.assertTrue(result["success"])
        self.assertEqual(result["content"], "First page\n")

    def test_list_files_filters_extension_case_insensitively(self):
        (self.directory / "resume.PDF").write_bytes(b"pdf")
        (self.directory / "notes.txt").write_text("notes", encoding="utf-8")

        result = fs_tools.list_files(str(self.directory), ".pdf")

        self.assertEqual([item["name"] for item in result], ["resume.PDF"])
        self.assertEqual(result[0]["size_bytes"], 3)

    def test_list_files_rejects_missing_directory(self):
        with self.assertRaises(NotADirectoryError):
            fs_tools.list_files(str(self.directory / "missing"))

    def test_write_file_creates_parent_directories(self):
        file_path = self.directory / "nested" / "resume.txt"

        result = fs_tools.write_file(str(file_path), "hello")

        self.assertTrue(result["success"])
        self.assertEqual(file_path.read_text(encoding="utf-8"), "hello")
        self.assertEqual(result["bytes_written"], 5)

    def test_search_is_case_insensitive_and_returns_context(self):
        file_path = self.directory / "resume.txt"
        file_path.write_text("Python developer; PYTHON mentor", encoding="utf-8")

        result = fs_tools.search_in_file(str(file_path), "python")

        self.assertTrue(result["success"])
        self.assertEqual([item["match"] for item in result["matches"]], ["Python", "PYTHON"])
        self.assertIn("developer", result["matches"][0]["context"])

    def test_search_rejects_empty_keyword(self):
        result = fs_tools.search_in_file(str(self.directory / "unused.txt"), "")

        self.assertFalse(result["success"])
        self.assertEqual(result["matches"], [])


if __name__ == "__main__":
    unittest.main()
