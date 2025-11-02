from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from inferag.core.base import SearchResult

class SearchRequest(BaseModel):
    query: str
    include_answer: bool = True
    include_raw_content: bool = False
    max_results: int = 10
    include_domains: Optional[List[str]] = None
    exclude_domains: Optional[List[str]] = None

class SearchResponse(BaseModel):
    query: str
    answer: str = ""
    follow_up_questions: List[str] = []
    images: List[str] = []
    results: List[Dict[str, Any]]
    response_time: float = 0
    error: Optional[str] = None

class QnARequest(BaseModel):
    query: str
    max_results: int = 10

class QnAResponse(BaseModel):
    query: str
    answer: str
    results: List[Dict[str, Any]]
    follow_up_questions: List[str] = []
    images: List[str] = []
    response_time: float = 0

class ExtractRequest(BaseModel):
    urls: List[str]

class ExtractResponse(BaseModel):
    results: List[Dict[str, Any]]
