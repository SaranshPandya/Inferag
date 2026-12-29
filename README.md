# Inferag - Scalable AI Crawler & Search

Upload files, then ask questions about them. Web search is off unless a request turns it on.

It runs on [OpenRouter](https://openrouter.ai) for answers, embeddings and web search,
Postgres with pgvector for documents, and optionally Supabase for logins. Each user
only sees their own files.

## Settings

Environment variables, or a `.env` file locally:

| Variable | Default | |
|---|---|---|
| `OPENROUTER_API_KEY` | required | |
| `OPENROUTER_MODEL` | required | writes the answers; must support tool calling for web search |
| `OPENROUTER_EMBED_MODEL` | `openai/text-embedding-3-small` | indexes the files; upload them again after changing it |
| `DATABASE_URL` | required | tables are created on first use |
| `SUPABASE_URL` | required for login | `https://<project>.supabase.co`; the project must use asymmetric JWT signing keys |
| `AUTH_DISABLED` | `false` | `true` turns login off, see below |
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

## Decision recall demo

When a policy changes, decision recall finds the past AI decisions that relied on the old
one, and rechecks which would come out differently. The demo has a made-up support agent
with 200 decisions. With the database from "Run locally" running:

```sh
poetry run python -m demo         # open http://localhost:8002
poetry run python -m demo.check   # the same without the page, with pass or fail
```

Both use a simulated model that is free and always follows the policy. Add `--live` to use
`OPENROUTER_MODEL` instead, which must support structured outputs. That makes about 680 calls,
so check the price first. The demo only replaces its own rows in the database.

The API is described in [docs/technical-design.md](docs/technical-design.md), and the reasons
behind it in [docs/architecture.md](docs/architecture.md). It needs login turned on, and isn't
ready for real customer data.

## Usage

With login on, send the user's Supabase access token as `Authorization: Bearer <token>`.

With `AUTH_DISABLED=true`, send a random UUID as `X-Session-Id` instead. The frontend
should create one per browser and keep it; whoever has it can see that browser's files.
Anyone can then use the API and spend your OpenRouter credit, so set a limit on the key.

```sh
ID="X-Session-Id: $(uuidgen)"

# Upload one or more files: PDF, DOCX, HTML, TXT, MD, CSV, JSON, ...
curl localhost:8001/documents -H "$ID" -F files=@report.pdf -F files=@notes.md

# Ask, using only your files
curl localhost:8001/qna -H "$ID" --json '{"query": "What was Q3 revenue?"}'

# Ask, using your files and the web
curl localhost:8001/qna -H "$ID" --json '{"query": "How does our Q3 compare to the market?", "web_search": true}'
```

`GET /documents` lists files and `DELETE /documents/{id}` removes one. Pass
`"document_ids": [...]` to use only some files. Citations such as `[2]` in an
answer refer to the second entry in `results`. `/search` takes the same options,
plus `include_domains` or `exclude_domains` for web results.
