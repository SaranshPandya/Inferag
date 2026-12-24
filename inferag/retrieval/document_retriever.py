import asyncio
import hashlib
from typing import Any, Dict, List, Optional

import numpy as np

from inferag.agents.ollama_client import OllamaClient
from inferag.core.base import BaseRetriever, SearchResult
from inferag.extraction.chunker import chunk_text
from inferag.extraction.file_extractor import ExtractionError, extract_file
from inferag.storage.document_store import DocumentStore

EMBED_BATCH_SIZE = 32


class DocumentRetriever(BaseRetriever):
    """Ingests uploaded files and finds the passages relevant to a query."""

    def __init__(self, store: DocumentStore, llm_client: OllamaClient):
        self.store = store
        self.llm_client = llm_client

    async def ingest(self, filename: str, data: bytes) -> Dict[str, Any]:
        chunks = await asyncio.to_thread(self._extract_chunks, filename, data)

        vectors: List[List[float]] = []
        for i in range(0, len(chunks), EMBED_BATCH_SIZE):
            batch = [content for _, content in chunks[i:i + EMBED_BATCH_SIZE]]
            vectors.extend(await self.llm_client.embed(batch, kind="document"))

        # The id is the content hash, so uploading a file again replaces it.
        document_id = hashlib.sha256(data).hexdigest()[:16]
        return await asyncio.to_thread(
            self.store.save, document_id, filename, len(data),
            self.llm_client.embed_model, chunks, _normalize(vectors),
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

    async def retrieve(self, query: str, top_k: int = 10,
                       document_ids: Optional[List[str]] = None) -> List[SearchResult]:
        documents = await asyncio.to_thread(self.store.list)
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

        vector = _normalize(await self.llm_client.embed([query], kind="query"))[0]
        matches = await asyncio.to_thread(
            self.store.search, vector, [d["id"] for d in documents], top_k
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


def _normalize(vectors: List[List[float]]) -> np.ndarray:
    matrix = np.array(vectors, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0, 1, norms)
