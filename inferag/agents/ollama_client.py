import asyncio
import json
from typing import List, Dict, Any, Optional, AsyncGenerator
import httpx
from inferag.settings import OLLAMA_URL, OLLAMA_MODEL, OLLAMA_TIMEOUT


class OllamaClient:
    def __init__(self, base_url: str = OLLAMA_URL, model: str = OLLAMA_MODEL):
        self.base_url = base_url.rstrip('/')
        self.model = model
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
    
    async def summarize_search_results(self, query: str, search_results: List[Dict[str, Any]]) -> str:
        context = "\\n\\n".join([
            f"Title: {result.get('title', 'N/A')}\\n"
            f"URL: {result.get('url', 'N/A')}\\n"
            f"Content: {result.get('content', 'N/A')[:500]}..."
            for result in search_results[:5]
        ])
        
        system_prompt = (
            "You are a helpful AI assistant that summarizes search results. "
            "Provide a comprehensive and accurate summary based on the search results provided."
        )
        
        prompt = (
            f"Query: {query}\\n\\n"
            f"Search Results:\\n{context}\\n\\n"
            f"Please provide a comprehensive summary that answers the user's query "
            f"based on the search results above. Be factual and cite relevant information."
        )
        
        response = await self.generate(prompt, system_prompt)
        return response.get("response", "")
    
    async def answer_question(self, question: str, context: str) -> str:
        system_prompt = (
            "You are a helpful AI assistant that answers questions based on provided context. "
            "Only use information from the context provided. If the context doesn't contain "
            "enough information to answer the question, say so clearly."
        )
        
        prompt = (
            f"Context:\\n{context}\\n\\n"
            f"Question: {question}\\n\\n"
            f"Please answer the question based solely on the context provided above."
        )
        
        response = await self.generate(prompt, system_prompt)
        return response.get("response", "")
    
    async def close(self):
        if self.session:
            await self.session.aclose()
            self.session = None
    
    async def __aenter__(self):
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()