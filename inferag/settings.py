import os
from dotenv import load_dotenv

load_dotenv()

# Postgres with pgvector
DATABASE_URL = os.getenv("DATABASE_URL")

# Users log in through this Supabase project
SUPABASE_URL = os.getenv("SUPABASE_URL")
# No login: each browser is told apart by the X-Session-Id it sends
AUTH_DISABLED = os.getenv("AUTH_DISABLED", "").lower() == "true"

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL")
OPENROUTER_EMBED_MODEL = os.getenv("OPENROUTER_EMBED_MODEL", "openai/text-embedding-3-small")
LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", "120"))

# Optional: search the web with this SearXNG server instead of OpenRouter
SEARXNG_URL = os.getenv("SEARXNG_URL")
MAX_SEARCH_RESULTS = int(os.getenv("MAX_SEARCH_RESULTS", "10"))
SEARCH_TIMEOUT = int(os.getenv("SEARCH_TIMEOUT", "30"))

# Vercel rejects requests over 4.5 MB
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "4"))
