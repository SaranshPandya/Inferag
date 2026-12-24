import asyncio
import json
from typing import List, Dict, Any, Optional, AsyncGenerator
import httpx
from inferag.settings import OLLAMA_URL, OLLAMA_MODEL, OLLAMA_EMBED_MODEL, OLLAMA_TIMEOUT

MAX_SOURCES_PER_KIND = 5
ANSWER_CONTEXT_TOKENS = 8192


class OllamaClient:
    def __init__(self, base_url: str = OLLAMA_URL, model: str = OLLAMA_MODEL,
                 embed_model: str = OLLAMA_EMBED_MODEL):
        self.base_url = base_url.rstrip('/')
        self.model = model
        self.embed_model = embed_model
        self.session = None
    
    async def _get_session(self) -> httpx.AsyncClient:
        if self.session is None:
            self.session = httpx.AsyncClient(timeout=OLLAMA_TIMEOUT)
        return self.session
    
    async def generate(self, prompt: str, system_prompt: Optional[str] = None, 
                      stream: bool = False, **kwargs) -> Dict[str, Any]:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": stream,
            "options": kwargs.get("options", {})
        }
        
        if system_prompt:
            payload["system"] = system_prompt
            
        try:
            session = await self._get_session()
            response = await session.post(
                f"{self.base_url}/api/generate",
                json=payload
            )
            response.raise_for_status()
            
            if stream:
                return await self._handle_stream_response(response)
            else:
                return response.json()
                
        except httpx.HTTPError as e:
            raise Exception(f"Ollama generation failed: {str(e)}")
        except json.JSONDecodeError as e:
            raise Exception(f"Failed to parse Ollama response: {str(e)}")
    
    async def _handle_stream_response(self, response: httpx.Response) -> Dict[str, Any]:
        complete_response = ""
        async for line in response.aiter_lines():
            if line.strip():
                try:
                    data = json.loads(line)
                    if data.get("response"):
                        complete_response += data["response"]
                    if data.get("done", False):
                        return {
                            "response": complete_response,
                            "done": True,
                            "model": data.get("model", self.model)
                        }
                except json.JSONDecodeError:
                    continue
        
        return {"response": complete_response, "done": True, "model": self.model}
    
    async def chat(self, messages: List[Dict[str, str]], stream: bool = False, 
                   **kwargs) -> Dict[str, Any]:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": stream,
            "options": kwargs.get("options", {})
        }
        
        try:
            session = await self._get_session()
            response = await session.post(
                f"{self.base_url}/api/chat",
                json=payload
            )
            response.raise_for_status()
            
            if stream:
                return await self._handle_chat_stream_response(response)
            else:
                return response.json()
                
        except httpx.HTTPError as e:
            raise Exception(f"Ollama chat failed: {str(e)}")
        except json.JSONDecodeError as e:
            raise Exception(f"Failed to parse Ollama response: {str(e)}")
    
    async def _handle_chat_stream_response(self, response: httpx.Response) -> Dict[str, Any]:
        complete_message = ""
        async for line in response.aiter_lines():
            if line.strip():
                try:
                    data = json.loads(line)
                    if data.get("message", {}).get("content"):
                        complete_message += data["message"]["content"]
                    if data.get("done", False):
                        return {
                            "message": {"role": "assistant", "content": complete_message},
                            "done": True,
                            "model": data.get("model", self.model)
                        }
                except json.JSONDecodeError:
                    continue
        
        return {
            "message": {"role": "assistant", "content": complete_message}, 
            "done": True, 
            "model": self.model
        }
    
    async def embed(self, texts: List[str], kind: str) -> List[List[float]]:
        """Embed texts; `kind` is "document" for stored text or "query" for a question."""
        if self.embed_model.startswith("nomic-embed-text"):
            # nomic models are trained with these task prefixes
            texts = [f"search_{kind}: {text}" for text in texts]

        try:
            session = await self._get_session()
            response = await session.post(
                f"{self.base_url}/api/embed",
                json={"model": self.embed_model, "input": texts}
            )
            if response.status_code == 404:
                raise Exception(
                    f"Embedding model '{self.embed_model}' not found, "
                    f"run: ollama pull {self.embed_model}"
                )
            response.raise_for_status()
            return response.json()["embeddings"]
        except httpx.HTTPError as e:
            raise Exception(f"Ollama embedding failed: {e or type(e).__name__}")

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

            content = result["content"]
            if kind == "document":
                page = f", page {result['page']}" if result.get("page") else ""
                header = f"[{number}] Uploaded document: {result['title']}{page}"
            else:
                header = f"[{number}] Web page: {result['title']} ({result['url']})"
                content = content[:500]
            sources.append(f"{header}\n{content}")

        system_prompt = (
            "You are a helpful AI assistant that answers questions using only the "
            "numbered sources provided. Cite the sources you use, like [1]. If the "
            "sources don't contain the answer, say so clearly instead of guessing."
        )
        prompt = "Sources:\n\n" + "\n\n".join(sources) + f"\n\nQuestion: {query}"

        # Ollama silently truncates prompts beyond its small default context.
        response = await self.generate(
            prompt, system_prompt, options={"num_ctx": ANSWER_CONTEXT_TOKENS}
        )
        return response.get("response", "")

    async def close(self):
        if self.session:
            await self.session.aclose()
            self.session = None
    
    async def __aenter__(self):
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()
