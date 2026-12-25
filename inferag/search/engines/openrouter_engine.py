from typing import List

from inferag.agents.openrouter_client import OpenRouterClient
from inferag.core.base import BaseSearchEngine, SearchResult
from inferag.settings import MAX_SEARCH_RESULTS

MAX_CHARACTERS_PER_RESULT = 1000


class OpenRouterSearchEngine(BaseSearchEngine):
    """Web search through OpenRouter's `openrouter:web_search` server tool."""

    def __init__(self, llm_client: OpenRouterClient):
        self.llm_client = llm_client

    async def search(self, query: str, **kwargs) -> List[SearchResult]:
        max_results = kwargs.get("max_results", MAX_SEARCH_RESULTS)
        parameters = {
            # Other engines can leave out the page content that answers are based on.
            "engine": "exa",
            "max_results": max_results,
            "max_characters": MAX_CHARACTERS_PER_RESULT,
            "max_uses": 1,
        }
        # The API accepts only one of the two.
        if kwargs.get("include_domains"):
            parameters["allowed_domains"] = kwargs["include_domains"]
        elif kwargs.get("exclude_domains"):
            parameters["excluded_domains"] = kwargs["exclude_domains"]

        message = await self.llm_client.chat(
            f"Use the web search tool to look up the following. Always search, even if "
            f"you know the answer. Then list the relevant facts with their "
            f"sources:\n\n{query}",
            tools=[{"type": "openrouter:web_search", "parameters": parameters}],
        )

        results = {}
        for annotation in message.get("annotations") or []:
            if annotation.get("type") != "url_citation":
                continue
            citation = annotation["url_citation"]
            # A page is annotated once per citation; keep it once.
            results.setdefault(citation["url"], SearchResult(
                url=citation["url"],
                title=citation.get("title") or citation["url"],
                content=(citation.get("content") or "")[:MAX_CHARACTERS_PER_RESULT],
                score=1.0,
            ))
        return list(results.values())[:max_results]

    async def close(self):
        pass
