import asyncio
import json
from typing import List, Dict, Any, Optional
import httpx
from inferag.core.base import BaseSearchEngine, SearchResult
from inferag.settings import SEARXNG_URL, SEARCH_TIMEOUT, MAX_SEARCH_RESULTS


class SearXNGEngine(BaseSearchEngine):
    def __init__(self, base_url: Optional[str] = SEARXNG_URL):
        self.base_url = (base_url or '').rstrip('/')
        self.session = None
    
    async def _get_session(self) -> httpx.AsyncClient:
        if self.session is None:
            self.session = httpx.AsyncClient(timeout=SEARCH_TIMEOUT)
        return self.session
    
    async def search(self, query: str, **kwargs) -> List[SearchResult]:
        if not self.base_url:
            raise Exception("Web search needs SEARXNG_URL to be set")

        max_results = kwargs.get('max_results', MAX_SEARCH_RESULTS)
        categories = kwargs.get('categories', 'general')
        format_type = kwargs.get('format', 'json')
        
        params = {
            'q': query,
            'format': format_type,
            'categories': categories,
            'pageno': 1,
        }
        
        try:
            session = await self._get_session()
            response = await session.get(f"{self.base_url}/search", params=params)
            response.raise_for_status()
            
            if format_type == 'json':
                data = response.json()
                return await self._parse_json_results(data, max_results)
            else:
                raise ValueError(f"Unsupported format: {format_type}")
                
        except httpx.HTTPError as e:
            raise Exception(f"SearXNG search failed: {str(e)}")
        except json.JSONDecodeError as e:
            raise Exception(f"Failed to parse SearXNG response: {str(e)}")
    
    async def _parse_json_results(self, data: Dict[str, Any], max_results: int) -> List[SearchResult]:
        results = []
        raw_results = data.get('results', [])
        
        for item in raw_results[:max_results]:
            try:
                result = SearchResult(
                    url=item.get('url', ''),
                    title=item.get('title', ''),
                    content=item.get('content', ''),
                    score=1.0,  # SearXNG doesn't provide scores, using default
                    metadata={
                        'engine': item.get('engine', ''),
                        'category': item.get('category', ''),
                        'publishedDate': item.get('publishedDate', ''),
                        'img_src': item.get('img_src', ''),
                        'thumbnail': item.get('thumbnail', ''),
                    }
                )
                results.append(result)
            except Exception as e:
                continue
                
        return results
    
    async def close(self):
        if self.session:
            await self.session.aclose()
            self.session = None
    
    async def __aenter__(self):
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()
