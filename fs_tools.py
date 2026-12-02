"""File-system tools for reading, listing, writing, and searching documents."""

from __future__ import annotations

import re
import importlib
import zipfile
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree


def _file_metadata(path: Path) -> dict:
    stat = path.stat()
    return {
        "name": path.name,
        "path": str(path.resolve()),
        "extension": path.suffix.lower(),
        "size_bytes": stat.st_size,
        "modified_at": datetime.fromtimestamp(stat.st_mtime).astimezone().isoformat(),
    }


def _extract_text(path: Path) -> str:
    extension = path.suffix.lower()
    if extension == ".txt":
        return path.read_text(encoding="utf-8-sig")
    if extension == ".pdf":
        try:
            pypdf = importlib.import_module("pypdf")
            pypdf_errors = importlib.import_module("pypdf.errors")
            PdfReader = pypdf.PdfReader
            PdfReadError = pypdf_errors.PdfReadError
        except ImportError as exc:
            raise ImportError("PDF support requires pypdf; install it with `pip install -r requirements.txt`.") from exc

        try:
            reader = PdfReader(str(path))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        except (OSError, PdfReadError, ValueError) as exc:
            raise ValueError(f"Could not read PDF: {exc}") from exc
    if extension == ".docx":
        try:
            with zipfile.ZipFile(path) as document:
                xml = document.read("word/document.xml")
            root = ElementTree.fromstring(xml)
        except (OSError, RuntimeError, zipfile.BadZipFile, KeyError, ElementTree.ParseError) as exc:
            raise ValueError(f"Could not read DOCX: {exc}") from exc

        namespaces = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        text_parts = []
        for element in root.iter():
            if element.tag == f"{{{namespaces['w']}}}t":
                text_parts.append(element.text or "")
            elif element.tag == f"{{{namespaces['w']}}}tab":
                text_parts.append("\t")
            elif element.tag in (
                f"{{{namespaces['w']}}}br",
                f"{{{namespaces['w']}}}cr",
                f"{{{namespaces['w']}}}p",
            ):
                text_parts.append("\n")
        return "".join(text_parts).strip()
    raise ValueError(f"Unsupported file type: {extension or '(no extension)'}")


def read_file(filepath: str) -> dict:
    """Read a TXT, PDF, or DOCX file and return its text and metadata."""
    path = Path(filepath)
    try:
        if not path.is_file():
            return {"success": False, "error": f"File does not exist: {filepath}"}
        content = _extract_text(path)
        return {"success": True, "content": content, "metadata": _file_metadata(path)}
    except (OSError, UnicodeError, ImportError, ValueError) as exc:
        return {"success": False, "error": str(exc)}


def list_files(directory: str, extension: str | None = None) -> list:
    """List files directly inside a directory, optionally filtered by extension."""
    path = Path(directory)
    if not path.is_dir():
        raise NotADirectoryError(f"Directory does not exist: {directory}")

    normalized_extension = None
    if extension:
        normalized_extension = extension.lower()
        if not normalized_extension.startswith("."):
            normalized_extension = f".{normalized_extension}"

    files = []
    for item in sorted(path.iterdir(), key=lambda entry: entry.name.casefold()):
        if item.is_file() and (
            normalized_extension is None or item.suffix.lower() == normalized_extension
        ):
            files.append(_file_metadata(item))
    return files


def write_file(filepath: str, content: str) -> dict:
    """Write UTF-8 text to a file, creating parent directories when needed."""
    path = Path(filepath)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        written = path.write_text(content, encoding="utf-8")
        return {
            "success": True,
            "path": str(path.resolve()),
            "bytes_written": len(content.encode("utf-8")),
            "characters_written": written,
        }
    except (OSError, UnicodeError, TypeError) as exc:
        return {"success": False, "error": str(exc)}


def search_in_file(filepath: str, keyword: str) -> dict:
    """Find case-insensitive keyword occurrences and return their surrounding text."""
    if not keyword:
        return {"success": False, "error": "Keyword must not be empty.", "matches": []}

    result = read_file(filepath)
    if not result["success"]:
        return {"success": False, "error": result["error"], "matches": []}

    content = result["content"]
    matches = []
    for match in re.finditer(re.escape(keyword), content, flags=re.IGNORECASE):
        start, end = match.span()
        matches.append(
            {
                "match": content[start:end],
                "start": start,
                "end": end,
                "context": content[max(0, start - 40) : min(len(content), end + 40)],
            }
        )
    return {
        "success": True,
        "keyword": keyword,
        "matches": matches,
        "metadata": result["metadata"],
    }
