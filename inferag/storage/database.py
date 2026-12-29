import logging
from contextlib import asynccontextmanager
from typing import Optional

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

-- Decision recall, explained in docs/technical-design.md
CREATE TABLE IF NOT EXISTS inferag.sources (
    owner_id   TEXT NOT NULL,
    id         BIGINT GENERATED ALWAYS AS IDENTITY,
    key        TEXT NOT NULL,              -- caller's stable name, e.g. 'refund-policy'
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (owner_id, id),
    UNIQUE (owner_id, key)
);
CREATE TABLE IF NOT EXISTS inferag.source_versions (
    owner_id       TEXT NOT NULL,
    id             BIGINT GENERATED ALWAYS AS IDENTITY,
    source_id      BIGINT NOT NULL,
    number         INTEGER NOT NULL,       -- 1, 2, 3 ... within the source
    content_hash   TEXT NOT NULL,
    effective_from TIMESTAMPTZ NOT NULL,   -- when it became true, not when it was uploaded
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    retracted_at   TIMESTAMPTZ,
    PRIMARY KEY (owner_id, id),
    UNIQUE (owner_id, source_id, number),
    FOREIGN KEY (owner_id, source_id) REFERENCES inferag.sources (owner_id, id)
);
CREATE TABLE IF NOT EXISTS inferag.passages (
    owner_id     TEXT NOT NULL,
    id           BIGINT GENERATED ALWAYS AS IDENTITY,
    version_id   BIGINT NOT NULL,
    position     INTEGER NOT NULL,
    heading      TEXT NOT NULL DEFAULT '',
    content      TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    PRIMARY KEY (owner_id, id),
    UNIQUE (owner_id, version_id, position),
    FOREIGN KEY (owner_id, version_id) REFERENCES inferag.source_versions (owner_id, id)
);
CREATE TABLE IF NOT EXISTS inferag.passage_changes (     -- the diff between two versions
    owner_id       TEXT NOT NULL,
    id             BIGINT GENERATED ALWAYS AS IDENTITY,
    old_version_id BIGINT NOT NULL,
    new_version_id BIGINT NOT NULL,
    old_passage_id BIGINT,                 -- NULL when added
    new_passage_id BIGINT,                 -- NULL when removed
    PRIMARY KEY (owner_id, id),
    CHECK (old_passage_id IS NOT NULL OR new_passage_id IS NOT NULL),
    FOREIGN KEY (owner_id, old_version_id) REFERENCES inferag.source_versions (owner_id, id),
    FOREIGN KEY (owner_id, new_version_id) REFERENCES inferag.source_versions (owner_id, id),
    FOREIGN KEY (owner_id, old_passage_id) REFERENCES inferag.passages (owner_id, id),
    FOREIGN KEY (owner_id, new_passage_id) REFERENCES inferag.passages (owner_id, id)
);
CREATE INDEX IF NOT EXISTS passage_changes_pair
    ON inferag.passage_changes (owner_id, old_version_id, new_version_id);
CREATE TABLE IF NOT EXISTS inferag.decisions (
    owner_id       TEXT NOT NULL,
    id             BIGINT GENERATED ALWAYS AS IDENTITY,
    external_id    TEXT NOT NULL,          -- idempotency key chosen by the caller
    request_hash   TEXT NOT NULL,          -- tells a retry from a conflicting reuse
    agent          TEXT NOT NULL,
    action         TEXT NOT NULL,          -- e.g. 'refund.decide'
    subject        TEXT,                   -- e.g. 'order:8812'
    model          TEXT NOT NULL,
    instructions   TEXT NOT NULL,          -- system prompt, without the evidence
    input          JSONB NOT NULL,         -- facts of the case, including tool results
    output_schema  JSONB NOT NULL,
    output         JSONB NOT NULL,
    compare_fields TEXT[] NOT NULL,        -- output fields that count as "the decision"
    occurred_at    TIMESTAMPTZ NOT NULL,
    as_of          TIMESTAMPTZ NOT NULL,   -- date whose rules apply; default occurred_at
    PRIMARY KEY (owner_id, id),
    UNIQUE (owner_id, external_id),
    CHECK (cardinality(compare_fields) > 0)
);
CREATE TABLE IF NOT EXISTS inferag.decision_evidence (
    owner_id    TEXT NOT NULL,
    decision_id BIGINT NOT NULL,
    passage_id  BIGINT NOT NULL,
    position    INTEGER NOT NULL,
    PRIMARY KEY (owner_id, decision_id, passage_id),
    FOREIGN KEY (owner_id, decision_id) REFERENCES inferag.decisions (owner_id, id) ON DELETE CASCADE,
    FOREIGN KEY (owner_id, passage_id) REFERENCES inferag.passages (owner_id, id)
);
CREATE INDEX IF NOT EXISTS decision_evidence_passage ON inferag.decision_evidence (owner_id, passage_id);
CREATE TABLE IF NOT EXISTS inferag.recalls (
    owner_id   TEXT NOT NULL,
    id         BIGINT GENERATED ALWAYS AS IDENTITY,
    source_id  BIGINT NOT NULL,
    reason     TEXT NOT NULL,
    runs       INTEGER NOT NULL DEFAULT 3 CHECK (runs BETWEEN 1 AND 5),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (owner_id, id),
    FOREIGN KEY (owner_id, source_id) REFERENCES inferag.sources (owner_id, id)
);
CREATE TABLE IF NOT EXISTS inferag.recall_items (
    owner_id             TEXT NOT NULL,
    recall_id            BIGINT NOT NULL,
    decision_id          BIGINT NOT NULL,
    governing_version_id BIGINT,           -- NULL when no version applies any more
    match                TEXT NOT NULL CHECK (match IN ('direct', 'possible')),
    status               TEXT NOT NULL DEFAULT 'pending' CHECK (status IN
        ('pending', 'unchanged', 'changed', 'uncertain', 'unreproducible', 'failed')),
    new_output           JSONB,
    error                TEXT,
    attempts             INTEGER NOT NULL DEFAULT 0,
    lease_token          UUID,
    leased_until         TIMESTAMPTZ,
    verdict              TEXT CHECK (verdict IN ('fix', 'keep')),
    reviewed_by          TEXT,
    reviewed_at          TIMESTAMPTZ,
    note                 TEXT,
    PRIMARY KEY (owner_id, recall_id, decision_id),
    FOREIGN KEY (owner_id, recall_id) REFERENCES inferag.recalls (owner_id, id) ON DELETE CASCADE,
    FOREIGN KEY (owner_id, decision_id) REFERENCES inferag.decisions (owner_id, id) ON DELETE CASCADE,
    FOREIGN KEY (owner_id, governing_version_id) REFERENCES inferag.source_versions (owner_id, id)
);
CREATE TABLE IF NOT EXISTS inferag.replay_runs (
    owner_id    TEXT NOT NULL,
    recall_id   BIGINT NOT NULL,
    decision_id BIGINT NOT NULL,
    arm         TEXT NOT NULL CHECK (arm IN ('old', 'new')),
    run         INTEGER NOT NULL,
    output      JSONB NOT NULL,
    model       TEXT NOT NULL,             -- as reported by the provider
    provider    TEXT,
    PRIMARY KEY (owner_id, recall_id, decision_id, arm, run),
    FOREIGN KEY (owner_id, recall_id, decision_id)
        REFERENCES inferag.recall_items (owner_id, recall_id, decision_id) ON DELETE CASCADE
);
ALTER TABLE inferag.sources ENABLE ROW LEVEL SECURITY;
ALTER TABLE inferag.source_versions ENABLE ROW LEVEL SECURITY;
ALTER TABLE inferag.passages ENABLE ROW LEVEL SECURITY;
ALTER TABLE inferag.passage_changes ENABLE ROW LEVEL SECURITY;
ALTER TABLE inferag.decisions ENABLE ROW LEVEL SECURITY;
ALTER TABLE inferag.decision_evidence ENABLE ROW LEVEL SECURITY;
ALTER TABLE inferag.recalls ENABLE ROW LEVEL SECURITY;
ALTER TABLE inferag.recall_items ENABLE ROW LEVEL SECURITY;
ALTER TABLE inferag.replay_runs ENABLE ROW LEVEL SECURITY;
"""


class StoreError(Exception):
    """The database can't be used; the message is safe to show to the user."""


class Database:
    """Opens connections and creates the tables on first use."""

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
