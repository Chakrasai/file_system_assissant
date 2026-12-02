# Resume File Assistant

A small Python project that combines local file-system tools with LLM function calling. Ask the assistant to inspect resumes, search for experience, or write a summary file. The model chooses when to call the tools; Python executes those calls and returns the results for the model to use.

## Features

- Read text from `.txt`, `.pdf`, and `.docx` files.
- List files in a directory and optionally filter by extension.
- Search documents case-insensitively and return matching text with surrounding context.
- Write UTF-8 text files, creating parent directories when needed.
- Let a Gemini or OpenAI model call these tools based on a natural-language request.
- Use the assistant through either the command line or a local browser UI.
- Restrict assistant tool access to a configured root directory.
- Read all supported resumes or search for a keyword locally without an LLM request.
- Create a per-resume summary text file when file writing is enabled.

## Requirements

- Python 3.10 or later.
- A Gemini API key or OpenAI API key for the LLM assistant.
- Dependencies listed in `requirements.txt`.

## Installation

From the project directory, create and activate a virtual environment in PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Gemini is the default provider. Set a Gemini API key for the current PowerShell session. Never put API keys in source code or commit them:

```powershell
$env:GEMINI_API_KEY = "your-new-gemini-api-key"
```

If a key has been exposed, revoke it and create a replacement before using the assistant. Create or manage Gemini keys in [Google AI Studio](https://aistudio.google.com/apikey). API access and free-tier quotas depend on Google's current account and model policies.

The default Gemini model is `gemini-4-hydrogen`. To select another model:

```powershell
$env:GEMINI_MODEL = "gemini-4-hydrogen"
```

To use OpenAI instead, set `OPENAI_API_KEY` and select the provider with `--provider openai`. Its default model is `gpt-4o-mini`.

## Use the LLM assistant

The `--root` option sets the directory the assistant's tools are allowed to access. Tool paths in queries are relative to that directory. The default root is the current working directory.

If the project contains a `resumes` folder, you can make it the root and refer to its files directly:

```powershell
python llm_file_assistant.py "Read all resumes in the folder" --root .\resumes
```

The provider defaults to Gemini; you can also specify it explicitly:

```powershell
python llm_file_assistant.py "Read all resumes in the folder" --root .\resumes --provider gemini
```

Or set the project directory as the root and refer to the `resumes` subfolder:

```powershell
python llm_file_assistant.py "Find resumes mentioning Python experience in the resumes folder" --root .
```

Other example requests:

```powershell
python llm_file_assistant.py "Find all resumes mentioning Python" --root .\resumes
python llm_file_assistant.py "Create a summary file for resume_john_doe.pdf" --root .\resumes
```

Select a model for one invocation:

```powershell
python llm_file_assistant.py "Summarize resume_john_doe.pdf" --root .\resumes --model gemini-4-hydrogen
```

Run `python llm_file_assistant.py --help` to see the available command-line options.

## Local browser UI

The browser UI uses FastAPI and Uvicorn. To save your provider key for future launches, copy `.env.example` to `.env` and add your key to the matching variable. The app loads this file automatically at startup; keep `.env` private and never commit or share it.

```powershell
# Copy the example once, then edit .env and set GEMINI_API_KEY or OPENAI_API_KEY.
Copy-Item .env.example .env
python -m uvicorn web_app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your browser. The allowed folder defaults to `resumes`; select a provider and enter a request in the chat box. Reading and keyword search run locally and do not require an API key. AI summaries and open-ended questions use the selected provider key; it is never requested or displayed in the browser. Each prompt is processed independently.

File writing is disabled by default in the UI. Turn on **Allow creating or overwriting files** to save a summary as `summary_<resume-name>.txt` next to its source. Writes remain confined to the allowed folder; existing files in it can be overwritten. Keep the server bound to `127.0.0.1` so it is only accessible from your computer.

## File tools

The tools are implemented in `fs_tools.py` and can also be called directly from Python:

| Function | Behavior |
| --- | --- |
| `read_file(filepath)` | Returns extracted text and file metadata for TXT, PDF, or DOCX files. |
| `list_files(directory, extension=None)` | Lists files directly inside a directory, optionally filtering by extension such as `.pdf`. |
| `write_file(filepath, content)` | Writes UTF-8 text, creating parent directories if necessary. |
| `search_in_file(filepath, keyword)` | Returns case-insensitive matches, character positions, and surrounding context. |

Example:

```python
from fs_tools import list_files, read_file, search_in_file, write_file

files = list_files("resumes", ".pdf")
resume = read_file(r"resumes\resume_john_doe.pdf")
matches = search_in_file(r"resumes\resume_john_doe.pdf", "Python")
result = write_file(r"summaries\john_doe.txt", "Summary goes here")
```

`read_file`, `search_in_file`, and `write_file` return dictionaries with a `success` field. `list_files` returns a list of file metadata and raises `NotADirectoryError` if the directory does not exist.

## How tool calling works

`llm_file_assistant.py` sends the user request and available tool definitions to the selected provider's OpenAI-compatible Chat Completions API. Gemini uses Google's OpenAI compatibility endpoint. If the model requests a tool call, the assistant validates the path against the configured root, runs the corresponding function in `fs_tools.py`, and sends the result back to the model. This repeats until the model responds or reaches the configured limit of eight tool-call rounds.

Resume contents are sent to the selected provider when needed to answer a request. Avoid using this assistant with documents you are not allowed to share with that provider.

## Limitations and safety notes

- Directory listing is not recursive. Ask for a specific folder when resumes are in subdirectories.
- PDF support extracts embedded text; scanned/image-only PDFs need OCR and may produce empty text.
- The assistant can only read TXT, PDF, and DOCX documents. `write_file` writes UTF-8 text.
- `--root` confines the assistant's read/write/list/search tool paths, but `write_file` can overwrite an existing file inside that root. Choose the root carefully and review write requests.
- The assistant reads local files only when its tools are called; it does not upload files as attachments.
- LLM summaries and interpretations can be inaccurate. Verify important conclusions against the original resume.

## Tests

Run the unit tests from the project directory:

```powershell
python -m unittest discover -s tests -v
```

The tests cover file reading, writing, searching, listing, provider configuration, write restrictions, and mocked LLM tool-call behavior. They do not make a live Gemini or OpenAI API request.
