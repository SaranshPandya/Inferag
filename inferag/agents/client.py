import httpx
from .schemas import SearchRequest, SearchResponse

class InferagClient:
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
        self.client = httpx.AsyncClient()

    async def search(self, query: str) -> SearchResponse:
        response = await self.client.post(f"{self.base_url}/search", json={"query": query})
        response.raise_for_status()
        return SearchResponse(**response.json())
