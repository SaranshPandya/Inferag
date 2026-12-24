# Inferag - Scalable AI Crawler & Search

Upload files, then ask questions about them. Web search is off unless a request turns it on.

## Setup

Needs Python 3.12+ and [Ollama](https://ollama.com):

```sh
ollama pull llama3.1:8b
ollama pull nomic-embed-text
poetry install
poetry run python run_server.py   # http://localhost:8001, interactive docs at /docs
```

Settings (environment or `.env`):

| Variable | Default | |
|---|---|---|
| `OLLAMA_URL` | `http://localhost:11434` | |
| `OLLAMA_MODEL` | `llama3.1:8b` | writes the answers |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | indexes the files; upload them again after changing it |
| `SEARXNG_URL` | none | only needed for web search |
| `DOCUMENTS_DB` | `data/documents.db` | put it on a volume when using Docker |
| `MAX_UPLOAD_MB` | `25` | per file |

## Usage

```sh
# Upload one or more files: PDF, DOCX, HTML, TXT, MD, CSV, JSON, ...
curl localhost:8001/documents -F files=@report.pdf -F files=@notes.md

# Ask, using only your files
curl localhost:8001/qna --json '{"query": "What was Q3 revenue?"}'

# Ask, using your files and the web
curl localhost:8001/qna --json '{"query": "How does our Q3 compare to the market?", "web_search": true}'
```

`GET /documents` lists files and `DELETE /documents/{id}` removes one. Pass
`"document_ids": [...]` to use only some files. Citations such as `[2]` in an
answer refer to the second entry in `results`. `/search` takes the same options.

Tests: `poetry run pytest`
