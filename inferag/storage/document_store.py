import logging
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional, Tuple

import psycopg
from psycopg.rows import dict_row

logger = logging.getLogger(__name__)

# A schema of its own keeps these tables apart from the frontend's. Row level
# security without policies also blocks Supabase's public Data API from them.
SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE SCHEMA IF NOT EXISTS inferag;
CREATE TABLE IF NOT EXISTS inferag.documents (
    user_id TEXT NOT NULL,
    id TEXT NOT NULL,
    filename TEXT NOT NULL,
    size INTEGER NOT NULL,
    embed_model TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, id)
);
CREATE TABLE IF NOT EXISTS inferag.chunks (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id TEXT NOT NULL,
    document_id TEXT NOT NULL,
    page INTEGER,
    content TEXT NOT NULL,
    embedding vector NOT NULL,
    FOREIGN KEY (user_id, document_id)
        REFERENCES inferag.documents (user_id, id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS chunks_document ON inferag.chunks (user_id, document_id);
ALTER TABLE inferag.documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE inferag.chunks ENABLE ROW LEVEL SECURITY;
"""

DOCUMENT_QUERY = """
SELECT d.id, d.filename, d.size, d.embed_model, d.created_at, COUNT(c.id) AS chunks
FROM inferag.documents d
LEFT JOIN inferag.chunks c ON c.user_id = d.user_id AND c.document_id = d.id
WHERE d.user_id = %s
"""


class StoreError(Exception):
    """The database can't be used; the message is safe to show to the user."""


class DocumentStore:
    """Each user's documents, chunks and embeddings, in Postgres with pgvector."""

    def __init__(self, database_url: Optional[str]):
        self.database_url = database_url
        self._schema_ready = False

    @asynccontextmanager
    async def _connect(self):
        """Open a connection and run the block in one transaction."""
        if not self.database_url:
            raise StoreError("DATABASE_URL is not set")
        try:
            # prepare_threshold=None: transaction poolers don't support prepared statements
            async with await psycopg.AsyncConnection.connect(
                self.database_url, row_factory=dict_row, prepare_threshold=None,
                connect_timeout=10,
            ) as db:
                if not self._schema_ready:
                    async with db.transaction():
                        # Several instances can start at once.
                        await db.execute("SELECT pg_advisory_xact_lock(724186)")
                        await db.execute(SCHEMA)
                    self._schema_ready = True
                yield db
        except psycopg.Error as e:
            # Driver messages name the host and user, so keep them out of responses.
            logger.exception("Database error")
            raise StoreError("Database error, see the server log") from e

    async def save(self, user_id: str, document_id: str, filename: str, size: int,
                   embed_model: str, chunks: List[Tuple[Optional[int], str]],
                   embeddings: List[List[float]]) -> Dict[str, Any]:
        """Store a document, replacing any existing one with the same id."""
        async with self._connect() as db:
            await db.execute(
                "DELETE FROM inferag.documents WHERE user_id = %s AND id = %s",
                (user_id, document_id),
            )
            await db.execute(
                "INSERT INTO inferag.documents (user_id, id, filename, size, embed_model) "
                "VALUES (%s, %s, %s, %s, %s)",
                (user_id, document_id, filename, size, embed_model),
            )
            async with db.cursor() as cursor:
                await cursor.executemany(
                    "INSERT INTO inferag.chunks (user_id, document_id, page, content, embedding) "
                    "VALUES (%s, %s, %s, %s, %s::vector)",
                    [
                        (user_id, document_id, page, content, str(vector))
                        for (page, content), vector in zip(chunks, embeddings, strict=True)
                    ],
                )
            cursor = await db.execute(
                DOCUMENT_QUERY + "AND d.id = %s GROUP BY d.user_id, d.id",
                (user_id, document_id),
            )
            return await cursor.fetchone()

    async def list(self, user_id: str) -> List[Dict[str, Any]]:
        async with self._connect() as db:
            cursor = await db.execute(
                DOCUMENT_QUERY + "GROUP BY d.user_id, d.id ORDER BY d.created_at DESC, d.filename",
                (user_id,),
            )
            return await cursor.fetchall()

    async def delete(self, user_id: str, document_id: str) -> bool:
        async with self._connect() as db:
            cursor = await db.execute(
                "DELETE FROM inferag.documents WHERE user_id = %s AND id = %s",
                (user_id, document_id),
            )
            return cursor.rowcount > 0

    async def search(self, user_id: str, query_embedding: List[float],
                     document_ids: List[str], top_k: int) -> List[Dict[str, Any]]:
        """Return the user's chunks closest to the query, best first."""
        async with self._connect() as db:
            cursor = await db.execute(
                "SELECT c.document_id, c.page, c.content, d.filename, "
                "       1 - (c.embedding <=> %(query)s::vector) AS score "
                "FROM inferag.chunks c "
                "JOIN inferag.documents d ON d.user_id = c.user_id AND d.id = c.document_id "
                "WHERE c.user_id = %(user)s AND c.document_id = ANY(%(ids)s) "
                "ORDER BY c.embedding <=> %(query)s::vector LIMIT %(top_k)s",
                {"query": str(query_embedding), "user": user_id,
                 "ids": document_ids, "top_k": top_k},
            )
            return await cursor.fetchall()
