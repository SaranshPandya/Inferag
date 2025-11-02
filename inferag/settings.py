import os
from dotenv import load_dotenv

load_dotenv()

# API_KEY = os.getenv("INFERAG_API_KEY")
DATABASE_URL = os.getenv("DATABASE_URL")

SEARXNG_URL = os.getenv("SEARXNG_URL")
OLLAMA_URL = os.getenv("OLLAMA_URL")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")

MAX_SEARCH_RESULTS = int(os.getenv("MAX_SEARCH_RESULTS", "10"))
SEARCH_TIMEOUT = int(os.getenv("SEARCH_TIMEOUT", "30"))
OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "120"))
