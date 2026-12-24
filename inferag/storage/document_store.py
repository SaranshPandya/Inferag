import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    size INTEGER NOT NULL,
    embed_model TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page INTEGER,
    content TEXT NOT NULL,
    embedding BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_document_id ON chunks(document_id);
"""

DOCUMENT_QUERY = """
SELECT d.id, d.filename, d.size, d.embed_model, d.created_at, COUNT(c.id) AS chunks
FROM documents d LEFT JOIN chunks c ON c.document_id = d.id
"""


class DocumentStore:
    """Documents, their chunks and embeddings, in one SQLite file.

    Methods are blocking and open their own connection, so they are safe to
    run in worker threads.
    """

    def __init__(self, path: str):
        self.path = path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db:
            db.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        return db

    def save(self, document_id: str, filename: str, size: int, embed_model: str,
             chunks: List[Tuple[Optional[int], str]], embeddings: np.ndarray) -> Dict[str, Any]:
        """Store a document, replacing any existing one with the same id."""
        with closing(self._connect()) as db, db:
            db.execute("DELETE FROM documents WHERE id = ?", (document_id,))
            db.execute(
                "INSERT INTO documents (id, filename, size, embed_model) VALUES (?, ?, ?, ?)",
                (document_id, filename, size, embed_model),
            )
            db.executemany(
                "INSERT INTO chunks (document_id, page, content, embedding) VALUES (?, ?, ?, ?)",
                [
                    (document_id, page, content, vector.astype(np.float32).tobytes())
                    for (page, content), vector in zip(chunks, embeddings, strict=True)
                ],
            )
            row = db.execute(
                DOCUMENT_QUERY + "WHERE d.id = ? GROUP BY d.id", (document_id,)
            ).fetchone()
            return dict(row)

    def list(self) -> List[Dict[str, Any]]:
        with closing(self._connect()) as db:
            rows = db.execute(DOCUMENT_QUERY + "GROUP BY d.id ORDER BY d.created_at DESC, d.filename")
            return [dict(row) for row in rows]

    def delete(self, document_id: str) -> bool:
        with closing(self._connect()) as db, db:
            return db.execute("DELETE FROM documents WHERE id = ?", (document_id,)).rowcount > 0

    def search(self, query_embedding: np.ndarray, document_ids: List[str],
               top_k: int) -> List[Dict[str, Any]]:
        """Return the chunks closest to the query. Embeddings must be unit length."""
        placeholders = ",".join("?" * len(document_ids))
        with closing(self._connect()) as db:
            rows = db.execute(
                f"SELECT id, embedding FROM chunks WHERE document_id IN ({placeholders})",
                document_ids,
            ).fetchall()
            if not rows:
                return []

            matrix = np.frombuffer(
                b"".join(row["embedding"] for row in rows), dtype=np.float32
            ).reshape(len(rows), -1)
            scores = matrix @ query_embedding.astype(np.float32)

            results = []
            for index in np.argsort(-scores)[:top_k]:
                row = db.execute(
                    "SELECT c.document_id, c.page, c.content, d.filename "
                    "FROM chunks c JOIN documents d ON d.id = c.document_id WHERE c.id = ?",
                    (rows[index]["id"],),
                ).fetchone()
                if row:
                    results.append({**dict(row), "score": float(scores[index])})
            return results
