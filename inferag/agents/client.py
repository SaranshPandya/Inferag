from pathlib import Path
from typing import List, Optional

import httpx
from .schemas import SearchResponse, UploadResponse

class InferagClient:
    def __init__(self, base_url: str = "http://localhost:8001",
                 access_token: Optional[str] = None):
        self.base_url = base_url
        self.client = httpx.AsyncClient(
            timeout=300,
            headers={"Authorization": f"Bearer {access_token}"} if access_token else {},
        )

    async def search(self, query: str, web_search: bool = False,
                     document_ids: Optional[List[str]] = None) -> SearchResponse:
        response = await self.client.post(f"{self.base_url}/search", json={
            "query": query,
            "web_search": web_search,
            "document_ids": document_ids,
        })
        response.raise_for_status()
        return SearchResponse(**response.json())

    async def upload(self, *paths: str) -> UploadResponse:
        files = [("files", (Path(p).name, Path(p).read_bytes())) for p in paths]
        response = await self.client.post(f"{self.base_url}/documents", files=files)
        response.raise_for_status()
        return UploadResponse(**response.json())
