# Inferag - Scalable AI Crawler & Search

Upload files, then ask questions about them. Web search is off unless a request turns it on.

It runs on [OpenRouter](https://openrouter.ai) for answers, embeddings and web search,
Postgres with pgvector for documents, and Supabase for logins. Each user only sees
their own files.

## Settings

Environment variables, or a `.env` file locally:

| Variable | Default | |
|---|---|---|
| `OPENROUTER_API_KEY` | required | |
| `OPENROUTER_MODEL` | required | writes the answers; must support tool calling for web search |
| `OPENROUTER_EMBED_MODEL` | `openai/text-embedding-3-small` | indexes the files; upload them again after changing it |
| `DATABASE_URL` | required | tables are created on first use |
| `SUPABASE_URL` | required | `https://<project>.supabase.co`; the project must use asymmetric JWT signing keys |
| `AUTH_DISABLED` | `false` | `true` skips login. For local development only |
| `MAX_UPLOAD_MB` | `4` | per file; Vercel rejects requests over 4.5 MB in total |
| `SEARXNG_URL` | none | searches the web with your own SearXNG instead of OpenRouter |

## Run locally

```sh
docker run -d -p 5432:5432 -e POSTGRES_PASSWORD=postgres pgvector/pgvector:pg17
export DATABASE_URL=postgresql://postgres:postgres@localhost:5432/postgres AUTH_DISABLED=true
poetry install
poetry run python run_server.py   # http://localhost:8001, interactive docs at /docs
```

`poetry run pytest` needs the same database, or another one in `TEST_DATABASE_URL`.
It deletes the `inferag` schema there, so never point it at real data.

## Deploy on Vercel

Import the repository and add the settings above. Use the database's pooled
connection string (Supabase: the transaction pooler, port 6543).

## Usage

Send the user's Supabase access token as `Authorization: Bearer <token>`.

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
answer refer to the second entry in `results`. `/search` takes the same options,
plus `include_domains` or `exclude_domains` for web results.
