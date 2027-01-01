import logging
import re
import time
from typing import Any, AsyncIterator, Dict, List, Optional
import httpx
from inferag.core.base import BaseSearchEngine
from inferag.search.engines.openrouter_engine import OpenRouterSearchEngine
from inferag.search.engines.searxng_engine import SearXNGEngine
from inferag.agents.openrouter_client import OpenRouterClient, format_sources
from inferag.retrieval.document_retriever import DocumentRetriever
from inferag.settings import DATABASE_URL, SEARCH_TIMEOUT, SEARXNG_URL
from inferag.storage.document_store import DocumentStore

logger = logging.getLogger(__name__)

# Enough to follow a conversation without letting the prompt grow without limit.
MAX_HISTORY_TURNS = 6
MAX_HISTORY_CHARACTERS = 2000
NO_DOCUMENTS = "No documents to answer from. Upload a file or turn on web search."


class InferagService:
    def __init__(self, search_engine: Optional[BaseSearchEngine] = None, 
                 llm_client: Optional[OpenRouterClient] = None,
                 document_store: Optional[DocumentStore] = None):
        self.llm_client = llm_client or OpenRouterClient()
        self.search_engine = search_engine or (
            SearXNGEngine() if SEARXNG_URL else OpenRouterSearchEngine(self.llm_client)
        )
        self.http = httpx.AsyncClient(timeout=SEARCH_TIMEOUT)
        self.document_store = document_store or DocumentStore(DATABASE_URL)
        self.document_retriever = DocumentRetriever(self.document_store, self.llm_client)
    
    async def search(self, query: str, user_id: str, include_answer: bool = True,
                    include_raw_content: bool = False, max_results: int = 10,
                    include_domains: Optional[List[str]] = None,
                    exclude_domains: Optional[List[str]] = None,
                    web_search: bool = False,
                    document_ids: Optional[List[str]] = None) -> Dict[str, Any]:
        
        try:
            formatted_results = await self._find_sources(
                query, user_id, max_results, web_search, document_ids,
                include_domains=include_domains, exclude_domains=exclude_domains
            )
            if include_raw_content:
                for result in formatted_results:
                    result["raw_content"] = result["content"]
            
            response_data = {
                "query": query,
                "follow_up_questions": [],
                "answer": "",
                "images": [],
                "results": formatted_results,
                "response_time": 0
            }
            
            if include_answer and formatted_results:
                try:
                    answer = await self.llm_client.answer_from_sources(
                        query, formatted_results
                    )
                    response_data["answer"] = answer
                    
                    follow_up_questions = await self._generate_follow_up_questions(
                        query, answer, formatted_results
                    )
                    response_data["follow_up_questions"] = follow_up_questions
                    
                except Exception as e:
                    response_data["answer"] = f"Error generating answer: {str(e)}"
            
            elif include_answer:
                response_data["answer"] = "No results found." if web_search else NO_DOCUMENTS
            
            return response_data
            
        except Exception as e:
            return {
                "query": query,
                "error": f"Search failed: {str(e)}",
                "results": [],
                "answer": "",
                "follow_up_questions": [],
                "images": [],
                "response_time": 0
            }
    
    async def _find_sources(self, query: str, user_id: str, max_results: int,
                            web_search: bool, document_ids: Optional[List[str]],
                            **web_options) -> List[Dict[str, Any]]:
        search_results = await self.document_retriever.retrieve(
            query, top_k=max_results, user_id=user_id, document_ids=document_ids
        )
        if web_search:
            search_results += await self.search_engine.search(
                query, max_results=max_results, **web_options
            )

        sources = []
        for result in search_results:
            is_document = "document_id" in result.metadata
            source = {
                "source": "document" if is_document else "web",
                "title": result.title,
                "url": result.url,
                "content": result.content,
                "score": result.score,
            }
            if is_document:
                source["document_id"] = result.metadata["document_id"]
                source["page"] = result.metadata["page"]
            else:
                source["published_date"] = result.metadata.get("publishedDate")
            sources.append(source)
        return sources

    async def stream_answer(self, query: str, user_id: str,
                            history: List[Dict[str, str]], max_results: int = 10,
                            web_search: bool = False,
                            document_ids: Optional[List[str]] = None
                            ) -> AsyncIterator[Dict[str, Any]]:
        """Yield events: sources, then deltas of the answer, done, follow_ups."""
        start_time = time.time()
        # Citation numbers in earlier answers point at other sources.
        history = [
            {
                "query": turn["query"][:MAX_HISTORY_CHARACTERS],
                "answer": re.sub(r"\s*\[\d+\]", "", turn["answer"])[:MAX_HISTORY_CHARACTERS],
            }
            for turn in history[-MAX_HISTORY_TURNS:]
        ]
        search_query = await self._standalone_query(query, history) if history else query
        sources = await self._find_sources(
            search_query, user_id, max_results, web_search, document_ids
        )
        yield {"type": "sources", "results": sources}

        answer = ""
        if sources:
            async for text in self.llm_client.stream_answer_from_sources(query, sources, history):
                answer += text
                yield {"type": "delta", "text": text}
            if not answer:
                raise Exception("The model returned an empty answer")
        else:
            yield {"type": "delta", "text": "No results found." if web_search else NO_DOCUMENTS}
        yield {"type": "done", "response_time": time.time() - start_time}

        if sources:
            questions = await self._generate_follow_up_questions(query, answer, sources, history)
            yield {"type": "follow_ups", "questions": questions}

    async def _standalone_query(self, query: str, history: List[Dict[str, str]]) -> str:
        """Rewrite a question like "why did it drop?" so it can be searched for."""
        conversation = "\n\n".join(f"User: {t['query']}\nAssistant: {t['answer']}" for t in history)
        try:
            message = await self.llm_client.chat(
                f"Conversation:\n\n{conversation}\n\nLatest question: {query}\n\n"
                "Rewrite the latest question so it makes sense without the conversation, "
                "filling in what words like \"it\" or \"that\" refer to. If it already does, "
                "repeat it unchanged. Don't answer it. Return only the question."
            )
            return (message.get("content") or "").strip() or query
        except Exception:
            # The search is worse without the rewrite, but can still work.
            logger.exception("Could not rewrite the question")
            return query

    async def _generate_follow_up_questions(self, query: str, answer: str,
                                            sources: List[Dict[str, Any]],
                                            history: Optional[List[Dict[str, str]]] = None
                                            ) -> List[str]:
        """Suggest questions the sources can answer, so none leads to a dead end."""
        asked = "\n".join([turn["query"] for turn in history or []] + [query])
        try:
            message = await self.llm_client.chat(
                f"{format_sources(sources)}\n\nQuestions already asked:\n{asked}\n\n"
                f"Latest answer:\n{answer}\n\n"
                "Suggest up to 3 short follow-up questions. Only include a question if the "
                "sources above state its answer and it hasn't been answered yet. Fewer is "
                "fine. Return only the questions, one per line, without numbering. If there "
                "are none, return NONE."
            )
        except Exception:
            logger.exception("Could not suggest follow-up questions")
            return []
        lines = (message.get("content") or "").splitlines()
        questions = [re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip() for line in lines]
        return [question for question in questions if question.endswith("?")][:3]

    async def qna_search(self, query: str, **kwargs) -> Dict[str, Any]:
        result = await self.search(query, include_answer=True, **kwargs)
        if result.get("error"):
            raise Exception(result["error"])
        
        return {
            "query": query,
            "answer": result.get("answer", ""),
            "results": result.get("results", []),
            "follow_up_questions": result.get("follow_up_questions", []),
            "images": result.get("images", []),
            "response_time": result.get("response_time", 0)
        }
    
    async def extract_content(self, urls: List[str]) -> List[Dict[str, Any]]:
        extracted_content = []
        
        for url in urls:
            try:
                response = await self.http.get(url)
                response.raise_for_status()
                
                from bs4 import BeautifulSoup
                soup = BeautifulSoup(response.text, 'html.parser')
                
                title = soup.find('title')
                title_text = title.get_text().strip() if title else ""
                
                for script in soup(["script", "style"]):
                    script.decompose()
                
                content = soup.get_text()
                content = ' '.join(content.split())[:1000]
                
                extracted_content.append({
                    "url": url,
                    "title": title_text,
                    "content": content
                })
                
            except Exception as e:
                extracted_content.append({
                    "url": url,
                    "title": "",
                    "content": f"Error extracting content: {str(e)}"
                })
        
        return extracted_content
    
    async def close(self):
        await self.search_engine.close()
        await self.llm_client.close()
        await self.http.aclose()
