import json
import logging
from typing import Any, AsyncIterator, Dict, List, Optional

import httpx

from inferag.settings import (
    LLM_TIMEOUT, OPENROUTER_API_KEY, OPENROUTER_EMBED_MODEL, OPENROUTER_MODEL
)

logger = logging.getLogger(__name__)

BASE_URL = "https://openrouter.ai/api/v1"
MAX_SOURCES_PER_KIND = 5

ANSWER_PROMPT = (
    "You are a helpful AI assistant that answers questions using only the "
    "numbered sources provided. Cite the sources you use, like [1]. If the "
    "sources don't contain the answer, say so clearly instead of guessing."
)
CONVERSATION_PROMPT = ANSWER_PROMPT + (
    " Use earlier messages only to understand what the question refers to. The "
    "sources in the last message are the only ones you may cite or rely on."
)


def format_sources(results: List[Dict[str, Any]]) -> str:
    """The best document passages and web results, as the model sees them.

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
    return "Sources:\n\n" + "\n\n".join(sources)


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

        data = await self._post(
            "/chat/completions", {"model": self.model, "messages": messages, **options}
        )
        choice = data["choices"][0]
        if choice.get("error"):
            raise Exception(f"OpenRouter error: {choice['error'].get('message')}")
        return choice["message"]

    async def chat_stream(self, messages: List[Dict[str, str]]) -> AsyncIterator[str]:
        """Yield the assistant's reply piece by piece."""
        if not self.api_key:
            raise Exception("OPENROUTER_API_KEY is not set")
        if not self.model:
            raise Exception("OPENROUTER_MODEL is not set")
        try:
            async with self.session.stream(
                "POST", f"{BASE_URL}/chat/completions",
                json={"model": self.model, "messages": messages, "stream": True},
                headers={"Authorization": f"Bearer {self.api_key}"},
            ) as response:
                if response.is_error:
                    await response.aread()
                    try:
                        error = response.json().get("error")
                    except ValueError:
                        error = None
                    self._raise_stream_error(error, response.status_code)
                async for line in response.aiter_lines():
                    # Lines starting with ":" only keep the connection open.
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        return
                    data = json.loads(payload)
                    choice = (data.get("choices") or [{}])[0]
                    # A provider can also fail halfway through the reply.
                    error = data.get("error") or choice.get("error")
                    if error:
                        self._raise_stream_error(error, response.status_code)
                    text = (choice.get("delta") or {}).get("content")
                    if text:
                        yield text
        except httpx.HTTPError as e:
            raise Exception(f"OpenRouter request failed: {e or type(e).__name__}") from e
        raise Exception("OpenRouter ended the reply early")

    @staticmethod
    def _raise_stream_error(error: Optional[Dict[str, Any]], status: int):
        logger.error("OpenRouter error %s: %s", status, error)
        error = error or {}
        # A failure halfway through a reply still has status 200.
        code = error.get("code") or (status if status >= 400 else "")
        raise Exception(f"OpenRouter error {code}".strip() + f": {error.get('message', 'unknown error')}")

    async def embed(self, texts: List[str]) -> List[List[float]]:
        data = await self._post("/embeddings", {"model": self.embed_model, "input": texts})
        return [item["embedding"] for item in sorted(data["data"], key=lambda d: d["index"])]

    async def answer_from_sources(self, query: str, results: List[Dict[str, Any]]) -> str:
        """Answer from the best document passages and web results."""
        prompt = f"{format_sources(results)}\n\nQuestion: {query}"
        return (await self.chat(prompt, ANSWER_PROMPT)).get("content") or ""

    def stream_answer_from_sources(self, query: str, results: List[Dict[str, Any]],
                                   history: List[Dict[str, str]]) -> AsyncIterator[str]:
        """Like `answer_from_sources`, piece by piece and aware of earlier turns."""
        messages = [{"role": "system", "content": CONVERSATION_PROMPT}]
        for turn in history:
            messages.append({"role": "user", "content": turn["query"]})
            messages.append({"role": "assistant", "content": turn["answer"]})
        messages.append({
            "role": "user", "content": f"{format_sources(results)}\n\nQuestion: {query}"
        })
        return self.chat_stream(messages)

    async def close(self):
        await self.session.aclose()
