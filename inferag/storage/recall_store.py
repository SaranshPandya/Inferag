from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID, uuid4

from psycopg.types.json import Jsonb

from inferag.recall.passages import compare
from inferag.storage.database import Database

# Finds the source's decisions that saw a version other than the governing one: the
# latest that was in force on the decision's date and hasn't been retracted.
TRACE = """
WITH seen AS (                             -- versions of this source each decision saw
    SELECT DISTINCT d.id AS decision_id, d.as_of, p.version_id
    FROM inferag.decisions d
    JOIN inferag.decision_evidence e ON e.owner_id = d.owner_id AND e.decision_id = d.id
    JOIN inferag.passages p ON p.owner_id = e.owner_id AND p.id = e.passage_id
    JOIN inferag.source_versions v ON v.owner_id = p.owner_id AND v.id = p.version_id
    WHERE d.owner_id = %(owner)s AND v.source_id = %(source)s
), governed AS (                           -- the version that should have applied
    SELECT s.*, g.id AS governing_id
    FROM seen s
    LEFT JOIN LATERAL (
        SELECT v.id FROM inferag.source_versions v
        WHERE v.owner_id = %(owner)s AND v.source_id = %(source)s
          AND v.retracted_at IS NULL AND v.effective_from <= s.as_of
        ORDER BY v.effective_from DESC, v.number DESC LIMIT 1
    ) g ON true
), matched AS (
    SELECT g.decision_id, g.governing_id,
           g.governing_id IS NULL OR EXISTS (
               SELECT 1 FROM inferag.passage_changes c
               JOIN inferag.decision_evidence e
                 ON e.owner_id = c.owner_id AND e.passage_id = c.old_passage_id
               WHERE c.owner_id = %(owner)s AND e.decision_id = g.decision_id
                 AND c.old_version_id = g.version_id AND c.new_version_id = g.governing_id
           ) AS direct,
           EXISTS (
               SELECT 1 FROM inferag.passage_changes c
               WHERE c.owner_id = %(owner)s AND c.old_passage_id IS NULL
                 AND c.old_version_id = g.version_id AND c.new_version_id = g.governing_id
           ) AS possible
    FROM governed g
    WHERE g.governing_id IS DISTINCT FROM g.version_id
)
INSERT INTO inferag.recall_items
    (owner_id, recall_id, decision_id, governing_version_id, match)
SELECT %(owner)s, %(recall)s, decision_id, governing_id,
       CASE WHEN bool_or(direct) THEN 'direct' ELSE 'possible' END
FROM matched m
WHERE (direct OR possible) AND NOT EXISTS (    -- already settled against this version
    SELECT 1 FROM inferag.recall_items i
    WHERE i.owner_id = %(owner)s AND i.decision_id = m.decision_id
      AND i.governing_version_id IS NOT DISTINCT FROM m.governing_id
      AND (i.verdict IS NOT NULL OR i.status = 'unchanged')
)
GROUP BY decision_id, governing_id
"""

# Pairs of versions that TRACE needs a comparison for: seen against governing, and
# seen against the newest, which `saw_changed` counts.
VERSION_PAIRS = """
WITH seen AS (
    SELECT DISTINCT d.as_of, p.version_id
    FROM inferag.decisions d
    JOIN inferag.decision_evidence e ON e.owner_id = d.owner_id AND e.decision_id = d.id
    JOIN inferag.passages p ON p.owner_id = e.owner_id AND p.id = e.passage_id
    JOIN inferag.source_versions v ON v.owner_id = p.owner_id AND v.id = p.version_id
    WHERE d.owner_id = %(owner)s AND v.source_id = %(source)s
), pairs AS (
    SELECT s.version_id AS old_id, (
        SELECT v.id FROM inferag.source_versions v
        WHERE v.owner_id = %(owner)s AND v.source_id = %(source)s
          AND v.retracted_at IS NULL AND v.effective_from <= s.as_of
        ORDER BY v.effective_from DESC, v.number DESC LIMIT 1
    ) AS new_id
    FROM seen s
    UNION
    SELECT s.version_id, %(newest)s::bigint FROM seen s
)
SELECT old_id, new_id FROM pairs
WHERE new_id IS NOT NULL AND new_id <> old_id AND NOT EXISTS (
    SELECT 1 FROM inferag.passage_changes c
    WHERE c.owner_id = %(owner)s AND c.old_version_id = old_id AND c.new_version_id = new_id
)
"""

SAW_CHANGED = """
SELECT COUNT(DISTINCT e.decision_id) AS n
FROM inferag.decision_evidence e
JOIN inferag.passages p ON p.owner_id = e.owner_id AND p.id = e.passage_id
JOIN inferag.source_versions v ON v.owner_id = p.owner_id AND v.id = p.version_id
WHERE e.owner_id = %(owner)s AND v.source_id = %(source)s
  AND (%(newest)s::bigint IS NULL OR EXISTS (
      SELECT 1 FROM inferag.passage_changes c
      WHERE c.owner_id = e.owner_id AND c.old_passage_id = e.passage_id
        AND c.new_version_id = %(newest)s
  ))
"""

CLAIM = """
WITH next AS MATERIALIZED (            -- a plain subquery can claim more than the limit
    SELECT decision_id FROM inferag.recall_items
    WHERE owner_id = %(owner)s AND recall_id = %(recall)s AND status = 'pending'
      AND (match = 'direct' OR %(include_possible)s)
      AND attempts < 3 AND (leased_until IS NULL OR leased_until < now())
    ORDER BY match, decision_id        -- 'direct' sorts before 'possible'
    LIMIT %(limit)s FOR UPDATE SKIP LOCKED
)
UPDATE inferag.recall_items i
SET lease_token = %(token)s, leased_until = now() + interval '5 minutes',
    attempts = attempts + 1
FROM next
WHERE i.owner_id = %(owner)s AND i.recall_id = %(recall)s
  AND i.decision_id = next.decision_id
RETURNING i.decision_id
"""

# What changed for one item: the passages it saw, and any that were added.
CHANGES = """
SELECT c.old_passage_id AS old_id, o.heading AS old_heading, o.content AS old_content,
       n.id AS new_id, n.heading AS new_heading, n.content AS new_content
FROM (
    SELECT DISTINCT p.version_id
    FROM inferag.decision_evidence e
    JOIN inferag.passages p ON p.owner_id = e.owner_id AND p.id = e.passage_id
    JOIN inferag.source_versions v ON v.owner_id = p.owner_id AND v.id = p.version_id
    WHERE e.owner_id = %(owner)s AND e.decision_id = %(decision)s AND v.source_id = %(source)s
) seen
JOIN inferag.passage_changes c ON c.owner_id = %(owner)s
    AND c.old_version_id = seen.version_id AND c.new_version_id = %(governing)s
LEFT JOIN inferag.passages o ON o.owner_id = c.owner_id AND o.id = c.old_passage_id
LEFT JOIN inferag.passages n ON n.owner_id = c.owner_id AND n.id = c.new_passage_id
WHERE c.old_passage_id IS NULL OR EXISTS (
    SELECT 1 FROM inferag.decision_evidence e
    WHERE e.owner_id = %(owner)s AND e.decision_id = %(decision)s
      AND e.passage_id = c.old_passage_id
)
ORDER BY c.id
"""

DECISION_COLUMNS = (
    "external_id, agent, action, subject, model, instructions, input, output_schema, "
    "output, compare_fields, occurred_at, as_of"
)


class RecallStore(Database):
    """Sources, decisions and recalls. Every query is limited to one owner."""

    # Sources

    async def add_version(self, owner_id: str, key: str, content_hash: str, effective_from,
                          passages: List[Dict[str, str]]) -> Dict[str, Any]:
        """Add a version, unless the latest one already has this content and date."""
        async with self._connect() as db:
            # The update locks the row, so two versions can't get the same number.
            cursor = await db.execute(
                "INSERT INTO inferag.sources (owner_id, key) VALUES (%s, %s) "
                "ON CONFLICT (owner_id, key) DO UPDATE SET key = excluded.key RETURNING id",
                (owner_id, key),
            )
            source_id = (await cursor.fetchone())["id"]
            cursor = await db.execute(
                "SELECT id, number, content_hash, effective_from, retracted_at "
                "FROM inferag.source_versions WHERE owner_id = %s AND source_id = %s "
                "ORDER BY number DESC LIMIT 1",
                (owner_id, source_id),
            )
            latest = await cursor.fetchone()
            if (latest and latest["content_hash"] == content_hash
                    and latest["effective_from"] == effective_from
                    and latest["retracted_at"] is None):
                version_id = latest["id"]
            else:
                cursor = await db.execute(
                    "INSERT INTO inferag.source_versions "
                    "(owner_id, source_id, number, content_hash, effective_from) "
                    "VALUES (%s, %s, %s, %s, %s) RETURNING id",
                    (owner_id, source_id, latest["number"] + 1 if latest else 1,
                     content_hash, effective_from),
                )
                version_id = (await cursor.fetchone())["id"]
                await cursor.executemany(
                    "INSERT INTO inferag.passages "
                    "(owner_id, version_id, position, heading, content, content_hash) "
                    "VALUES (%s, %s, %s, %s, %s, %s)",
                    [(owner_id, version_id, i, p["heading"], p["content"], p["content_hash"])
                     for i, p in enumerate(passages)],
                )
            return next(v for v in await self._versions(db, owner_id, source_id)
                        if v["id"] == version_id)

    async def get_source(self, owner_id: str, key: str) -> Optional[Dict[str, Any]]:
        async with self._connect() as db:
            source_id = await self._source_id(db, owner_id, key)
            if source_id is None:
                return None
            return {"key": key, "versions": await self._versions(db, owner_id, source_id)}

    async def retract(self, owner_id: str, key: str, number: int) -> bool:
        async with self._connect() as db:
            cursor = await db.execute(
                "UPDATE inferag.source_versions v SET retracted_at = COALESCE(retracted_at, now()) "
                "FROM inferag.sources s WHERE s.owner_id = v.owner_id AND s.id = v.source_id "
                "AND s.owner_id = %s AND s.key = %s AND v.number = %s",
                (owner_id, key, number),
            )
            return cursor.rowcount > 0

    @staticmethod
    async def _source_id(db, owner_id: str, key: str, lock: bool = False) -> Optional[int]:
        cursor = await db.execute(
            "SELECT id FROM inferag.sources WHERE owner_id = %s AND key = %s"
            + (" FOR UPDATE" if lock else ""),
            (owner_id, key),
        )
        row = await cursor.fetchone()
        return row and row["id"]

    @staticmethod
    async def _versions(db, owner_id: str, source_id: int) -> List[Dict[str, Any]]:
        cursor = await db.execute(
            "SELECT v.id, v.number, v.effective_from, v.created_at, v.retracted_at, "
            "       json_agg(json_build_object('id', p.id, 'heading', p.heading, "
            "           'content', p.content) ORDER BY p.position) AS passages "
            "FROM inferag.source_versions v "
            "JOIN inferag.passages p ON p.owner_id = v.owner_id AND p.version_id = v.id "
            "WHERE v.owner_id = %s AND v.source_id = %s "
            "GROUP BY v.owner_id, v.id ORDER BY v.number",
            (owner_id, source_id),
        )
        return await cursor.fetchall()

    # Decisions

    async def log_decision(self, owner_id: str, decision: Dict[str, Any],
                           request_hash: str) -> Dict[str, Any]:
        evidence = decision["evidence"]
        async with self._connect() as db:
            cursor = await db.execute(
                "SELECT COUNT(*) AS n FROM inferag.passages "
                "WHERE owner_id = %s AND id = ANY(%s::bigint[])", (owner_id, evidence),
            )
            if (await cursor.fetchone())["n"] != len(evidence):
                raise ValueError("evidence has unknown or repeated passage ids")
            cursor = await db.execute(
                f"INSERT INTO inferag.decisions (owner_id, request_hash, {DECISION_COLUMNS}) "
                "VALUES (%(owner)s, %(request_hash)s, %(external_id)s, %(agent)s, %(action)s, "
                "%(subject)s, %(model)s, %(instructions)s, %(input)s, %(output_schema)s, "
                "%(output)s, %(compare_fields)s, %(occurred_at)s, %(as_of)s) "
                "ON CONFLICT (owner_id, external_id) DO NOTHING RETURNING id",
                {**decision, "owner": owner_id, "request_hash": request_hash,
                 "as_of": decision["as_of"] or decision["occurred_at"],
                 **{k: Jsonb(decision[k]) for k in ("input", "output_schema", "output")}},
            )
            row = await cursor.fetchone()
            if row is None:
                cursor = await db.execute(
                    "SELECT id, request_hash FROM inferag.decisions "
                    "WHERE owner_id = %s AND external_id = %s",
                    (owner_id, decision["external_id"]),
                )
                row = await cursor.fetchone()
                if row is None:  # deleted between the two queries
                    return {"status": "invalid", "error": "deleted meanwhile, send it again"}
                same = row["request_hash"] == request_hash
                return {"id": row["id"], "status": "duplicate" if same else "conflict"}
            await cursor.executemany(
                "INSERT INTO inferag.decision_evidence VALUES (%s, %s, %s, %s)",
                [(owner_id, row["id"], passage_id, i) for i, passage_id in enumerate(evidence)],
            )
            return {"id": row["id"], "status": "created"}

    async def get_decision(self, owner_id: str, decision_id: int) -> Optional[Dict[str, Any]]:
        async with self._connect() as db:
            decision = await self._decision(db, owner_id, decision_id)
            if decision is None:
                return None
            cursor = await db.execute(
                "SELECT recall_id, match, status, new_output, verdict "
                "FROM inferag.recall_items WHERE owner_id = %s AND decision_id = %s "
                "ORDER BY recall_id", (owner_id, decision_id),
            )
            return {**decision, "recalls": await cursor.fetchall()}

    async def delete_decision(self, owner_id: str, decision_id: int) -> bool:
        async with self._connect() as db:
            cursor = await db.execute(
                "DELETE FROM inferag.decisions WHERE owner_id = %s AND id = %s",
                (owner_id, decision_id),
            )
            return cursor.rowcount > 0

    @staticmethod
    async def _decision(db, owner_id: str, decision_id: int) -> Optional[Dict[str, Any]]:
        cursor = await db.execute(
            f"SELECT id, {DECISION_COLUMNS} FROM inferag.decisions "
            "WHERE owner_id = %s AND id = %s", (owner_id, decision_id),
        )
        decision = await cursor.fetchone()
        if decision is None:
            return None
        cursor = await db.execute(
            "SELECT p.id, p.heading, p.content, v.source_id, s.key AS source, v.number AS version "
            "FROM inferag.decision_evidence e "
            "JOIN inferag.passages p ON p.owner_id = e.owner_id AND p.id = e.passage_id "
            "JOIN inferag.source_versions v ON v.owner_id = p.owner_id AND v.id = p.version_id "
            "JOIN inferag.sources s ON s.owner_id = v.owner_id AND s.id = v.source_id "
            "WHERE e.owner_id = %s AND e.decision_id = %s ORDER BY e.position",
            (owner_id, decision_id),
        )
        return {**decision, "evidence": await cursor.fetchall()}

    # Recalls

    async def create_recall(self, owner_id: str, key: str, reason: str,
                            runs: int) -> Optional[Dict[str, Any]]:
        """Find the outdated decisions. Makes no model calls."""
        async with self._connect() as db:
            # Locks the source, so two recalls don't store the same comparison twice.
            source_id = await self._source_id(db, owner_id, key, lock=True)
            if source_id is None:
                return None
            params = {"owner": owner_id, "source": source_id}
            cursor = await db.execute(
                "SELECT id FROM inferag.source_versions WHERE owner_id = %(owner)s "
                "AND source_id = %(source)s AND retracted_at IS NULL "
                "ORDER BY number DESC LIMIT 1", params,
            )
            newest = await cursor.fetchone()
            params["newest"] = newest and newest["id"]

            cursor = await db.execute(VERSION_PAIRS, params)
            for pair in await cursor.fetchall():
                await self._store_changes(db, owner_id, pair["old_id"], pair["new_id"])

            cursor = await db.execute(
                "INSERT INTO inferag.recalls (owner_id, source_id, reason, runs) "
                "VALUES (%s, %s, %s, %s) RETURNING id", (owner_id, source_id, reason, runs),
            )
            params["recall"] = recall_id = (await cursor.fetchone())["id"]
            await db.execute(TRACE, params)

            cursor = await db.execute(
                "SELECT COUNT(*) FILTER (WHERE match = 'direct') AS direct, "
                "       COUNT(*) FILTER (WHERE match = 'possible') AS possible, "
                "       (SELECT COUNT(*) FROM inferag.decisions WHERE owner_id = %(owner)s) "
                "           AS decisions "
                "FROM inferag.recall_items WHERE owner_id = %(owner)s AND recall_id = %(recall)s",
                params,
            )
            counts = await cursor.fetchone()
            cursor = await db.execute(SAW_CHANGED, params)
            return {
                "id": recall_id,
                "decisions": counts["decisions"],
                "saw_changed": (await cursor.fetchone())["n"],
                "direct": counts["direct"],
                "possible": counts["possible"],
                "model_calls": counts["direct"] * 2 * runs,
                "model_calls_possible": counts["possible"] * 2 * runs,
            }

    @staticmethod
    async def _store_changes(db, owner_id: str, old_id: int, new_id: int) -> None:
        cursor = await db.execute(
            "SELECT id, version_id, heading, content, content_hash FROM inferag.passages "
            "WHERE owner_id = %s AND version_id = ANY(%s) ORDER BY position",
            (owner_id, [old_id, new_id]),
        )
        passages = defaultdict(list)
        for passage in await cursor.fetchall():
            passages[passage["version_id"]].append(passage)
        await cursor.executemany(
            "INSERT INTO inferag.passage_changes "
            "(owner_id, old_version_id, new_version_id, old_passage_id, new_passage_id) "
            "VALUES (%s, %s, %s, %s, %s)",
            [(owner_id, old_id, new_id, before, after)
             for before, after in compare(passages[old_id], passages[new_id])],
        )

    async def get_recall(self, owner_id: str, recall_id: int) -> Optional[Dict[str, Any]]:
        async with self._connect() as db:
            cursor = await db.execute(
                "SELECT r.id, s.key AS source, r.reason, r.runs, r.created_at "
                "FROM inferag.recalls r "
                "JOIN inferag.sources s ON s.owner_id = r.owner_id AND s.id = r.source_id "
                "WHERE r.owner_id = %s AND r.id = %s", (owner_id, recall_id),
            )
            recall = await cursor.fetchone()
            if recall is None:
                return None
            cursor = await db.execute(
                "SELECT match, status, verdict, COUNT(*) AS n FROM inferag.recall_items "
                "WHERE owner_id = %s AND recall_id = %s GROUP BY match, status, verdict",
                (owner_id, recall_id),
            )
            counts: Dict[str, Dict[str, int]] = {"match": {}, "status": {}, "verdict": {}}
            for row in await cursor.fetchall():
                for kind, count in counts.items():
                    if row[kind] is not None:
                        count[row[kind]] = count.get(row[kind], 0) + row["n"]
            return {**recall, "counts": counts}

    async def list_items(self, owner_id: str, recall_id: int, status: Optional[str],
                         after: int, limit: int) -> List[Dict[str, Any]]:
        async with self._connect() as db:
            cursor = await db.execute(
                "SELECT i.decision_id, d.external_id, d.agent, d.action, d.subject, "
                "       d.occurred_at, d.input, d.output, d.compare_fields, i.match, i.status, "
                "       i.new_output, i.error, i.verdict, i.reviewed_by, i.reviewed_at, i.note "
                "FROM inferag.recall_items i "
                "JOIN inferag.decisions d ON d.owner_id = i.owner_id AND d.id = i.decision_id "
                "WHERE i.owner_id = %(owner)s AND i.recall_id = %(recall)s "
                "  AND i.decision_id > %(after)s "
                "  AND (%(status)s::text IS NULL OR i.status = %(status)s) "
                "ORDER BY i.decision_id LIMIT %(limit)s",
                {"owner": owner_id, "recall": recall_id, "status": status,
                 "after": after, "limit": limit},
            )
            return await cursor.fetchall()

    async def get_item(self, owner_id: str, recall_id: int,
                       decision_id: int) -> Optional[Dict[str, Any]]:
        """One result, with what changed and every run."""
        item = await self.get_replay(owner_id, recall_id, decision_id)
        if item is None:
            return None
        async with self._connect() as db:
            cursor = await db.execute(
                "SELECT match, status, new_output, error, verdict, reviewed_by, reviewed_at, note "
                "FROM inferag.recall_items "
                "WHERE owner_id = %s AND recall_id = %s AND decision_id = %s",
                (owner_id, recall_id, decision_id),
            )
            result = await cursor.fetchone()
            if result is None:
                return None
            cursor = await db.execute(
                "SELECT arm, run, output, model, provider FROM inferag.replay_runs "
                "WHERE owner_id = %s AND recall_id = %s AND decision_id = %s "
                "ORDER BY arm DESC, run", (owner_id, recall_id, decision_id),
            )
            return {
                **result, "decision": item["decision"], "changes": item["changes"],
                "runs": await cursor.fetchall(),
            }

    async def claim(self, owner_id: str, recall_id: int, limit: int,
                    include_possible: bool) -> Tuple[UUID, List[int]]:
        token = uuid4()
        async with self._connect() as db:
            # Workers that died on their last attempt never reported back.
            await db.execute(
                "UPDATE inferag.recall_items SET status = 'failed', "
                "error = COALESCE(error, 'The replay stopped before finishing') "
                "WHERE owner_id = %s AND recall_id = %s AND status = 'pending' "
                "AND attempts >= 3 AND leased_until < now()", (owner_id, recall_id),
            )
            cursor = await db.execute(CLAIM, {
                "owner": owner_id, "recall": recall_id, "limit": limit, "token": token,
                "include_possible": include_possible,
            })
            return token, [row["decision_id"] for row in await cursor.fetchall()]

    async def remaining(self, owner_id: str, recall_id: int, include_possible: bool) -> int:
        async with self._connect() as db:
            cursor = await db.execute(
                "SELECT COUNT(*) AS n FROM inferag.recall_items WHERE owner_id = %s "
                "AND recall_id = %s AND status = 'pending' AND (match = 'direct' OR %s)",
                (owner_id, recall_id, include_possible),
            )
            return (await cursor.fetchone())["n"]

    async def get_replay(self, owner_id: str, recall_id: int,
                         decision_id: int) -> Optional[Dict[str, Any]]:
        """Everything needed to replay one item."""
        async with self._connect() as db:
            cursor = await db.execute(
                "SELECT r.source_id, r.runs, i.governing_version_id "
                "FROM inferag.recall_items i "
                "JOIN inferag.recalls r ON r.owner_id = i.owner_id AND r.id = i.recall_id "
                "WHERE i.owner_id = %s AND i.recall_id = %s AND i.decision_id = %s",
                (owner_id, recall_id, decision_id),
            )
            item = await cursor.fetchone()
            decision = item and await self._decision(db, owner_id, decision_id)
            if decision is None:
                return None
            cursor = await db.execute(CHANGES, {
                "owner": owner_id, "decision": decision_id,
                "source": item["source_id"], "governing": item["governing_version_id"],
            })
            changes = [
                {
                    "old_id": row["old_id"],
                    **{
                        side: row[f"{side}_id"] and {
                            "id": row[f"{side}_id"], "heading": row[f"{side}_heading"],
                            "content": row[f"{side}_content"],
                        }
                        for side in ("old", "new")
                    },
                }
                for row in await cursor.fetchall()
            ]
            if item["governing_version_id"] is None:
                changes = [
                    {"old_id": p["id"], "new": None,
                     "old": {k: p[k] for k in ("id", "heading", "content")}}
                    for p in decision["evidence"] if p["source_id"] == item["source_id"]
                ]
            return {**item, "decision": decision, "changes": changes}

    async def finish(self, owner_id: str, recall_id: int, decision_id: int, token: UUID,
                     status: str, new_output: Optional[Dict[str, Any]],
                     runs: List[Dict[str, Any]]) -> bool:
        """Save a result, unless someone else has claimed the item since."""
        async with self._connect() as db:
            cursor = await db.execute(
                "UPDATE inferag.recall_items SET status = %s, new_output = %s, error = NULL, "
                "lease_token = NULL, leased_until = NULL WHERE owner_id = %s AND recall_id = %s "
                "AND decision_id = %s AND status = 'pending' AND lease_token = %s",
                (status, None if new_output is None else Jsonb(new_output),
                 owner_id, recall_id, decision_id, token),
            )
            if cursor.rowcount == 0:
                return False
            await cursor.executemany(
                "INSERT INTO inferag.replay_runs VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                [(owner_id, recall_id, decision_id, r["arm"], r["run"], Jsonb(r["output"]),
                  r["model"], r["provider"]) for r in runs],
            )
            return True

    async def fail(self, owner_id: str, recall_id: int, decision_id: int, token: UUID,
                   error: str) -> None:
        """Let the item be tried again, or give up after the third attempt."""
        async with self._connect() as db:
            await db.execute(
                "UPDATE inferag.recall_items SET error = %s, lease_token = NULL, "
                "leased_until = NULL, "
                "status = CASE WHEN attempts >= 3 THEN 'failed' ELSE status END "
                "WHERE owner_id = %s AND recall_id = %s AND decision_id = %s "
                "AND status = 'pending' AND lease_token = %s",
                (error[:500], owner_id, recall_id, decision_id, token),
            )

    async def review(self, owner_id: str, recall_id: int, decision_id: int, verdict: str,
                     note: Optional[str]) -> Optional[bool]:
        """None if there is no such item, False if it hasn't been replayed yet."""
        async with self._connect() as db:
            cursor = await db.execute(
                "SELECT status FROM inferag.recall_items WHERE owner_id = %s "
                "AND recall_id = %s AND decision_id = %s FOR UPDATE",
                (owner_id, recall_id, decision_id),
            )
            item = await cursor.fetchone()
            if item is None:
                return None
            if item["status"] == "pending":
                return False
            await db.execute(
                "UPDATE inferag.recall_items SET verdict = %s, note = %s, reviewed_by = %s, "
                "reviewed_at = now() "
                "WHERE owner_id = %s AND recall_id = %s AND decision_id = %s",
                (verdict, note, owner_id, owner_id, recall_id, decision_id),
            )
            return True
