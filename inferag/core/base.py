from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from pydantic import BaseModel

class SearchResult(BaseModel):
    url: str
    title: str
    content: str
    score: float = 0.0
    metadata: Dict[str, Any] = {}

class BaseSearchEngine(ABC):
    @abstractmethod
    async def search(self, query: str, **kwargs) -> List[SearchResult]:
        pass

class BaseCrawler(ABC):
    @abstractmethod
    async def crawl(self, urls: List[str], **kwargs) -> List[SearchResult]:
        pass

class BaseContentExtractor(ABC):
    @abstractmethod
    async def extract(self, content: str, url: str) -> SearchResult:
        pass

class BaseRetriever(ABC):
    @abstractmethod
    async def retrieve(self, query: str, top_k: int = 10) -> List[SearchResult]:
        pass
