from datetime import datetime
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from inferag.core.base import SearchResult

class SearchRequest(BaseModel):
    query: str
    web_search: bool = False
    document_ids: Optional[List[str]] = None  # None searches all documents
    include_answer: bool = True
    include_raw_content: bool = False
    max_results: int = Field(10, ge=1, le=20)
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

class ConversationTurn(BaseModel):
    query: str
    answer: str

class StreamRequest(BaseModel):
    query: str = Field(min_length=1)
    web_search: bool = False
    document_ids: Optional[List[str]] = None  # None searches all documents
    max_results: int = Field(10, ge=1, le=20)
    history: List[ConversationTurn] = Field([], max_length=50)  # oldest first

class QnARequest(BaseModel):
    query: str
    web_search: bool = False
    document_ids: Optional[List[str]] = None  # None searches all documents
    max_results: int = Field(10, ge=1, le=20)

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

class DocumentInfo(BaseModel):
    id: str
    filename: str
    size: int
    chunks: int
    created_at: datetime

class UploadError(BaseModel):
    filename: str
    error: str

class UploadResponse(BaseModel):
    documents: List[DocumentInfo]
    errors: List[UploadError] = []
