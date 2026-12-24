import asyncio
import hashlib
from typing import Any, Dict, List, Optional

from inferag.agents.openrouter_client import OpenRouterClient
from inferag.core.base import BaseRetriever, SearchResult
from inferag.extraction.chunker import chunk_text
from inferag.extraction.file_extractor import ExtractionError, extract_file
from inferag.storage.document_store import DocumentStore

EMBED_BATCH_SIZE = 32


class DocumentRetriever(BaseRetriever):
    """Ingests uploaded files and finds the passages relevant to a query."""

    def __init__(self, store: DocumentStore, llm_client: OpenRouterClient):
        self.store = store
        self.llm_client = llm_client

    async def ingest(self, user_id: str, filename: str, data: bytes) -> Dict[str, Any]:
        chunks = await asyncio.to_thread(self._extract_chunks, filename, data)

        vectors: List[List[float]] = []
        for i in range(0, len(chunks), EMBED_BATCH_SIZE):
            batch = [content for _, content in chunks[i:i + EMBED_BATCH_SIZE]]
            vectors.extend(await self.llm_client.embed(batch))

        # The id is the content hash, so uploading a file again replaces it.
        document_id = hashlib.sha256(data).hexdigest()[:16]
        return await self.store.save(
            user_id, document_id, filename, len(data),
            self.llm_client.embed_model, chunks, vectors,
        )

    @staticmethod
    def _extract_chunks(filename: str, data: bytes):
        chunks = [
            (section.page, chunk)
            for section in extract_file(filename, data)
            for chunk in chunk_text(section.text)
        ]
        if not chunks:
            raise ExtractionError("No text found in file")
        return chunks

    async def retrieve(self, query: str, top_k: int = 10, *, user_id: str,
                       document_ids: Optional[List[str]] = None) -> List[SearchResult]:
        documents = await self.store.list(user_id)
        if document_ids is not None:
            missing = set(document_ids) - {d["id"] for d in documents}
            if missing:
                raise ValueError(f"Unknown document ids: {', '.join(sorted(missing))}")
            documents = [d for d in documents if d["id"] in document_ids]
        if not documents:
            return []

        # Embeddings from different models can't be compared.
        stale = [d["filename"] for d in documents
                 if d["embed_model"] != self.llm_client.embed_model]
        if stale:
            raise ValueError(
                f"Documents embedded with a different model than "
                f"'{self.llm_client.embed_model}', upload them again: {', '.join(stale)}"
            )

        vector = (await self.llm_client.embed([query]))[0]
        matches = await self.store.search(
            user_id, vector, [d["id"] for d in documents], top_k
        )
        return [
            SearchResult(
                url=f"document://{m['document_id']}",
                title=m["filename"],
                content=m["content"],
                score=m["score"],
                metadata={"document_id": m["document_id"], "page": m["page"]},
            )
            for m in matches
        ]
