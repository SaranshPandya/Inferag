from typing import List, Dict, Any, Optional
import httpx
from inferag.core.base import BaseSearchEngine
from inferag.search.engines.openrouter_engine import OpenRouterSearchEngine
from inferag.search.engines.searxng_engine import SearXNGEngine
from inferag.agents.openrouter_client import OpenRouterClient
from inferag.retrieval.document_retriever import DocumentRetriever
from inferag.settings import DATABASE_URL, SEARCH_TIMEOUT, SEARXNG_URL
from inferag.storage.document_store import DocumentStore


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
            search_results = await self.document_retriever.retrieve(
                query, top_k=max_results, user_id=user_id, document_ids=document_ids
            )
            if web_search:
                search_results += await self.search_engine.search(
                    query, max_results=max_results,
                    include_domains=include_domains, exclude_domains=exclude_domains
                )
            
            formatted_results = []
            for result in search_results:
                is_document = "document_id" in result.metadata
                formatted_result = {
                    "source": "document" if is_document else "web",
                    "title": result.title,
                    "url": result.url,
                    "content": result.content,
                    "score": result.score,
                }
                if is_document:
                    formatted_result["document_id"] = result.metadata["document_id"]
                    formatted_result["page"] = result.metadata["page"]
                else:
                    formatted_result["published_date"] = result.metadata.get("publishedDate")
                
                if include_raw_content:
                    formatted_result["raw_content"] = result.content
                
                formatted_results.append(formatted_result)
            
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
                        query, answer
                    )
                    response_data["follow_up_questions"] = follow_up_questions
                    
                except Exception as e:
                    response_data["answer"] = f"Error generating answer: {str(e)}"
            
            elif include_answer:
                response_data["answer"] = (
                    "No results found." if web_search else
                    "No documents to answer from. Upload files to /documents "
                    "or set web_search to true."
                )
            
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
    
    async def _generate_follow_up_questions(self, original_query: str, 
                                          answer: str) -> List[str]:
        try:
            prompt = (
                f"Based on the original query '{original_query}' and this answer:\n\n"
                f"{answer}\n\n"
                f"Generate 3 relevant follow-up questions that a user might ask. "
                f"Return only the questions, one per line, without numbering."
            )
            
            response = await self.llm_client.chat(prompt)
            questions = [
                q.strip() for q in (response.get("content") or "").split("\n")
                if q.strip() and not q.strip().startswith(("1.", "2.", "3.", "-", "*"))
            ]
            
            return questions[:3]
            
        except Exception:
            return []
    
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
