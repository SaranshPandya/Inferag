import json
import logging
from typing import Any, Dict, List, Optional

import httpx

from inferag.settings import (
    LLM_TIMEOUT, OPENROUTER_API_KEY, OPENROUTER_EMBED_MODEL, OPENROUTER_MODEL
)

logger = logging.getLogger(__name__)

BASE_URL = "https://openrouter.ai/api/v1"
MAX_SOURCES_PER_KIND = 5


class OpenRouterClient:
    def __init__(self, api_key: Optional[str] = OPENROUTER_API_KEY,
                 model: Optional[str] = OPENROUTER_MODEL,
                 embed_model: str = OPENROUTER_EMBED_MODEL):
        self.api_key = api_key
        self.model = model
        self.embed_model = embed_model
        self.session = httpx.AsyncClient(timeout=LLM_TIMEOUT)

    async def _post(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        if not self.api_key:
            raise Exception("OPENROUTER_API_KEY is not set")
        try:
            response = await self.session.post(
                f"{BASE_URL}{path}",
                json=payload,
                headers={"Authorization": f"Bearer {self.api_key}"},
            )
        except httpx.HTTPError as e:
            raise Exception(f"OpenRouter request failed: {e or type(e).__name__}") from e

        try:
            data = response.json()
        except ValueError:
            data = {}
        # A provider can fail after OpenRouter has already answered with status 200.
        if response.is_error or data.get("error"):
            # The provider's own reason is only in the metadata.
            logger.error("OpenRouter error %s: %s", response.status_code, data.get("error"))
            message = (data.get("error") or {}).get("message", "unknown error")
            raise Exception(f"OpenRouter error {response.status_code}: {message}")
        return data

    async def chat(self, prompt: str, system_prompt: Optional[str] = None,
                   **options) -> Dict[str, Any]:
        """Return the assistant message. `options` are extra request fields."""
        if not self.model:
            raise Exception("OPENROUTER_MODEL is not set")
        messages = [{"role": "user", "content": prompt}]
        if system_prompt:
            messages.insert(0, {"role": "system", "content": system_prompt})

        data = await self._complete({"model": self.model, "messages": messages, **options})
        return data["choices"][0]["message"]

    async def _complete(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        data = await self._post("/chat/completions", payload)
        choice = data["choices"][0]
        if choice.get("error"):
            raise Exception(f"OpenRouter error: {choice['error'].get('message')}")
        return data

    async def decide(self, model: str, instructions: str, prompt: str,
                     output_schema: Dict[str, Any]) -> Dict[str, Any]:
        """Return a JSON answer, with the model and provider that gave it.

        Never pass tools here: replaying a decision must not repeat its actions.
        """
        data = await self._complete({
            "model": model,
            "messages": [
                {"role": "system", "content": instructions},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "decision", "strict": True, "schema": output_schema},
            },
        })
        try:
            output = json.loads(data["choices"][0]["message"].get("content") or "")
        except ValueError as e:
            raise Exception("The model didn't answer with JSON") from e
        return {
            "output": output, "model": data.get("model") or model,
            "provider": data.get("provider"),
        }

    async def embed(self, texts: List[str]) -> List[List[float]]:
        data = await self._post("/embeddings", {"model": self.embed_model, "input": texts})
        return [item["embedding"] for item in sorted(data["data"], key=lambda d: d["index"])]

    async def answer_from_sources(self, query: str, results: List[Dict[str, Any]]) -> str:
        """Answer from the best document passages and web results.

        Citations like [2] are 1-based positions in `results`.
        """
        used = {"document": 0, "web": 0}
        sources = []
        for number, result in enumerate(results, start=1):
            kind = result["source"]
            if used[kind] == MAX_SOURCES_PER_KIND:
                continue
            used[kind] += 1

            if kind == "document":
                page = f", page {result['page']}" if result.get("page") else ""
                header = f"[{number}] Uploaded document: {result['title']}{page}"
            else:
                header = f"[{number}] Web page: {result['title']} ({result['url']})"
            sources.append(f"{header}\n{result['content']}")

        system_prompt = (
            "You are a helpful AI assistant that answers questions using only the "
            "numbered sources provided. Cite the sources you use, like [1]. If the "
            "sources don't contain the answer, say so clearly instead of guessing."
        )
        prompt = "Sources:\n\n" + "\n\n".join(sources) + f"\n\nQuestion: {query}"
        return (await self.chat(prompt, system_prompt)).get("content") or ""

    async def close(self):
        await self.session.aclose()
