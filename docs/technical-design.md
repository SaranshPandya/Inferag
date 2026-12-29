# Decision recall: technical design

Status: the first version and a demo are built, but it hasn't run with a real model yet. Read this first, then
[architecture.md](architecture.md) for how the parts fit together and why.

## 1. The problem

An AI agent approves refunds using a policy document. The policy turns out to be
wrong, or changes while the agent keeps using the old copy. Correcting the document
fixes future decisions. It doesn't say which past decisions were affected.

Decision recall answers three questions when a source changes:

1. Which past decisions relied on what changed?
2. Which of them would come out differently now?
3. What did a person decide to do about each one?

### Running example

The numbers below are used throughout, and are what the demo must reproduce.

| | Decisions |
|---|---|
| Logged by the support agent | 200 |
| Saw the refund-window passage | 120 |
| Were made after the new policy took effect | 80 |
| Come out differently under the new policy | 31 |

The refund window went from 60 to 30 days. The 31 are orders returned on days 31 to 60.
The other 49 were approved or refused correctly either way.

### Scope of the first version

| In | Out, for now |
|---|---|
| Text and Markdown sources with versions | Connectors that watch Drive, Notion, etc. |
| Decisions logged through the API | Automatic SDK instrumentation |
| Finding and rechecking affected decisions | Undoing actions, such as clawing back a refund |
| A person marking each result `fix` or `keep` | Automatic correction |
| Decisions made by one model call | Rechecking multi-step agent runs |
| One owner per account, as today | Organizations, roles, machine API keys |

## 2. Terms

| Term | Meaning |
|---|---|
| **Source** | Something agents rely on, with a stable name such as `refund-policy`. A memory from another tool is a source with one passage. |
| **Version** | An unchangeable copy of a source, with the date it became true. |
| **Passage** | A paragraph of a version. The unit that is compared and traced. |
| **Decision** | One structured output from an agent: its input, output, model and evidence. |
| **Evidence** | The passages that were in front of the model. |
| **Recall** | One investigation: every decision that saw an outdated version of a source. |
| **Replay** | Asking the model again, with no side effects. |

## 3. Which rules applied?

A changed policy doesn't make every old decision wrong. A refund approved in March under
March's policy was correct, even if the policy changed in April. So each version has
`effective_from`, the date it became true, and each decision has `as_of`, the date whose
rules apply to it.

> The **governing version** of a decision is the version, not retracted, with the latest
> `effective_from` on or before the decision's `as_of`. Ties go to the higher version number.
>
> A decision is **outdated** if it saw a version other than its governing version.

This one rule covers every case:

| Case | What the user does | Decisions affected |
|---|---|---|
| Policy changed on 1 April | Adds a version effective 1 April | Those from 1 April that still saw the old one |
| Policy was wrong all along | Adds a version with the original date | All that saw the wrong one |
| Document was poisoned or fake | Retracts the version | All that saw it, judged by the version before it |
| No valid version is left | Retracts the only version | All that saw it, replayed without that evidence |

`as_of` defaults to the time of the decision. The caller can set it, for example to the
purchase date if the policy in force at purchase applies.

## 4. Data model

New tables, in the existing `inferag` schema. The `documents` and `chunks` tables and their
endpoints stay as they are. They can't be reused because they keep no history, and because
chunks overlap: one edit shifts the text of later chunks, so unchanged text would look changed.

`owner_id` holds the same user id as `documents.user_id` today. It is part of every key, so
the database itself refuses a link between two owners' rows.

```sql
CREATE TABLE inferag.sources (
    owner_id   TEXT NOT NULL,
    id         BIGINT GENERATED ALWAYS AS IDENTITY,
    key        TEXT NOT NULL,              -- caller's stable name, e.g. 'refund-policy'
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (owner_id, id),
    UNIQUE (owner_id, key)
);
CREATE TABLE inferag.source_versions (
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
CREATE TABLE inferag.passages (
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
CREATE TABLE inferag.passage_changes (     -- the diff between two versions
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
CREATE INDEX passage_changes_pair
    ON inferag.passage_changes (owner_id, old_version_id, new_version_id);
CREATE TABLE inferag.decisions (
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
CREATE TABLE inferag.decision_evidence (
    owner_id    TEXT NOT NULL,
    decision_id BIGINT NOT NULL,
    passage_id  BIGINT NOT NULL,
    position    INTEGER NOT NULL,
    PRIMARY KEY (owner_id, decision_id, passage_id),
    FOREIGN KEY (owner_id, decision_id) REFERENCES inferag.decisions (owner_id, id) ON DELETE CASCADE,
    FOREIGN KEY (owner_id, passage_id) REFERENCES inferag.passages (owner_id, id)
);
CREATE INDEX decision_evidence_passage ON inferag.decision_evidence (owner_id, passage_id);
CREATE TABLE inferag.recalls (
    owner_id   TEXT NOT NULL,
    id         BIGINT GENERATED ALWAYS AS IDENTITY,
    source_id  BIGINT NOT NULL,
    reason     TEXT NOT NULL,
    runs       INTEGER NOT NULL DEFAULT 3 CHECK (runs BETWEEN 1 AND 5),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (owner_id, id),
    FOREIGN KEY (owner_id, source_id) REFERENCES inferag.sources (owner_id, id)
);
CREATE TABLE inferag.recall_items (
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
CREATE TABLE inferag.replay_runs (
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
-- ... and the same for each table above, as for the existing tables
```

Rules the application keeps:

- Versions, passages, decisions and evidence are never updated, except to set `retracted_at`.
- A version is saved together with its passages, in one transaction.
- A decision is saved together with its evidence, or not at all.

## 5. Algorithms

### 5.1 Splitting into passages

Split on Markdown headings and blank lines, without overlap. Each passage keeps its nearest
heading. The hash is SHA-256 of the heading and text with whitespace collapsed, so reflowing a
paragraph isn't a change, but moving it under another heading is. PDF and DOCX can follow through the existing `extract_file`.

### 5.2 Comparing two versions

1. Pair passages with equal hashes. These are unchanged and aren't stored.
2. Pair the rest by `difflib` similarity if at least 0.6, those under the same heading first,
   then the most similar. These are **modified**.
3. Leftover old passages are **removed**; leftover new ones are **added**.

Pairing only helps show the change and swap evidence. If a rewrite is paired badly it becomes
one removal and one addition, and the decision is still found. The 0.6 is a starting point to
tune on real documents.

### 5.3 Finding affected decisions

Creating a recall runs in one transaction:

1. Find each pair of (version seen, governing version) among the source's decisions, and of
   (version seen, newest version), used to count who saw the rule that changed.
2. Compare the pairs that have no stored diff yet.
3. Insert the outdated decisions, with one of two match types:
   - **direct**: a passage the decision saw was modified, removed or retracted.
   - **possible**: only additions. The decision never saw the new passage, but might have come
     out differently with it, such as a new "no refunds on sale items" rule.

A decision already reviewed, or found unchanged, against the same governing version is skipped.

```sql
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
```

Each item stores its governing version, so later uploads don't change a recall in progress.

### 5.4 Replay

Models vary between runs, so one different answer proves little. Each decision is therefore
replayed in two arms, three times each by default:

- **old**: the original evidence. Can the recorded decision be reproduced at all?
- **new**: the same input with corrected evidence. Is the outcome different?

The corrected evidence is the original list with modified passages swapped, removed ones
dropped and added ones appended. Evidence from other sources stays as it was.

The prompt is rebuilt by `build_prompt` in `inferag/recall/replay.py`. Agents should build theirs
with it too; otherwise a replay asks a slightly different question.

Every call uses the recorded model, instructions, input and output schema, with temperature 0
where supported, and **no tools**. Tool results from the original run are part of `input`.
Nothing is sent, paid or written outside Inferag.

Only `compare_fields`, such as `approved` and `amount`, are compared. Wording is ignored. The
first matching row wins:

| Result | Condition | Next step |
|---|---|---|
| `failed` | A call failed, or output didn't match the schema, on 3 attempts | Person |
| `unreproducible` | Any old run differs from the recorded output | Person |
| `uncertain` | New runs disagree with each other | Person |
| `unchanged` | New runs all match the recorded output | None |
| `changed` | New runs all agree on something else | Person |

`changed` is evidence, not proof: it shows the outcome differs when the evidence differs. It
doesn't show the model's original reasoning. The interface must say "would change", never
"was wrong".

**Cost:** calls = items x 2 x runs. The example needs 80 x 2 x 3 = **480 calls**. At a
guessed 1,000 input and 100 output tokens each, that is about 530,000 tokens. The API returns
the call count before any replay starts.

### 5.5 Claiming work

Vercel has no long-running workers, so Postgres is the queue. Each `replay` request claims a
few items, commits, calls the model with no transaction open, then saves the results.

```sql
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
```

`MATERIALIZED` is required. In testing, the same query with a plain subquery ignored its limit
and claimed all 201 items when asked for 10.

Saving a result requires the `lease_token` to still match, so a slow worker can't overwrite
the one that took over. If a worker dies, its items can be claimed again after 5 minutes. After
the third attempt an item becomes `failed`; an expired lease on a third attempt is marked
`failed` by the next `replay` request.

## 6. API

Same login as today. An id belonging to someone else returns 404.

| Endpoint | Purpose |
|---|---|
| `POST /sources/{key}/versions` | Add a version; creates the source the first time |
| `GET /sources/{key}` | List versions and passages, with passage ids |
| `POST /sources/{key}/versions/{number}/retract` | Mark a version as never valid |
| `POST /decisions` | Log up to 100 decisions |
| `GET /decisions/{id}` | One decision, with its evidence and recalls |
| `DELETE /decisions/{id}` | Erase a decision and its results |
| `POST /recalls` | Find affected decisions; makes no model calls |
| `GET /recalls/{id}` | Counts by match, status and verdict |
| `GET /recalls/{id}/items?status=changed` | Results, in pages |
| `GET /recalls/{id}/items/{decision_id}` | One result, with what changed and every run |
| `POST /recalls/{id}/replay` | Process the next few items |
| `POST /recalls/{id}/items/{decision_id}/review` | Record `fix` or `keep`, and a note |

### Add a version

```json
POST /sources/refund-policy/versions
{"content": "## Refunds\n\nRefunds are allowed within 30 days.", "effective_from": "2026-04-01T00:00:00Z"}

201 {"number": 2, "passages": [{"id": 41, "heading": "Refunds", "content": "Refunds are allowed within 30 days."}]}
```

Sending the content and date of the latest version again returns that version, not a new one.

### Log a decision

```json
POST /decisions
{"decisions": [{
  "external_id": "ticket-8812-refund",
  "agent": "support-agent",
  "action": "refund.decide",
  "subject": "order:8812",
  "model": "some/model",
  "instructions": "Decide the refund using only the policy provided.",
  "input": {"order_age_days": 45, "amount": 80},
  "output_schema": {"type": "object", "properties": {"approved": {"type": "boolean"}, "amount": {"type": "number"}}, "required": ["approved", "amount"], "additionalProperties": false},
  "output": {"approved": true, "amount": 80},
  "compare_fields": ["approved", "amount"],
  "evidence": [12, 14],
  "occurred_at": "2026-04-09T10:12:00Z"
}]}

200 {"results": [{"external_id": "ticket-8812-refund", "id": 907, "status": "created"}]}
```

Each decision gets its own status, so one bad entry doesn't reject the batch:

- `created`: saved.
- `duplicate`: the same `external_id` and content. Safe to retry.
- `conflict`: the same `external_id` with different content. Not saved.
- `invalid`: unknown evidence, no evidence, or `output` doesn't match its schema.

### Run a recall

```json
POST /recalls
{"source": "refund-policy", "reason": "Window reduced to 30 days"}

201 {"id": 5, "decisions": 200, "saw_changed": 120, "direct": 80, "possible": 0, "model_calls": 480, "model_calls_possible": 0}

POST /recalls/5/replay
{"limit": 5, "include_possible": false}

200 {"processed": 5, "remaining": 75}
```

The caller repeats `replay` until `remaining` is 0. If `processed` is 0 while some remain,
another request holds them, so wait a little. `possible` items are left out unless asked
for, since a broad addition can match every decision that used the source.

## 7. The code

| File | What it does |
|---|---|
| `inferag/storage/database.py` | Connections and tables, shared by both stores |
| `inferag/storage/recall_store.py` | SQL for sections 4 and 5 |
| `inferag/recall/passages.py` | Splitting and comparing; no database or network |
| `inferag/recall/replay.py` | Builds prompts, swaps evidence, classifies results |
| `inferag/recall/service.py` | Runs the steps in order |
| `inferag/api/routes/recall.py` | The endpoints |
| `inferag/agents/openrouter_client.py` | `decide` returns a structured answer with the model and provider used |
| `demo/` | The demo in section 9 |

Replay must raise errors, unlike `InferagService.search`, which returns some failures as answer text. A failure
recorded as an answer would look like a changed decision.

## 8. Testing

Tests follow the existing pattern: a real Postgres, and only OpenRouter's HTTP API faked.

- **Which rules applied:** each row of the table in section 3, plus ties and custom `as_of`.
- **Comparing:** modified, removed, added, moved and reflowed passages.
- **Finding:** the 200, 120, 80 funnel; additions; settled items skipped; owners kept apart.
- **Replay:** each result in 5.4, and a check that requests never contain tools.
- **Queue:** two workers never share an item; expired leases; late results refused.
- **API:** retries, conflicts and other owners' ids.

### What has been checked so far

The tests cover the list above, and the demo passes with the simulated model. **Nothing has run
against a real model yet**, so how reliable replay is remains unknown. Finding 10,000 affected among 100,000 decisions,
with 500,000 evidence rows, took 1.0 and 2.6 seconds in two runs on a development container.

## 9. The demo

A made-up support agent makes 200 decisions from a fixed seed. You change the policy on a page
and watch the recall; `python -m demo.check` does the same without the page and measures it. The orders follow a simple rule, so the right answer for each is known in advance.

- **Offline:** a simulated model that applies the rule, for tests and repeatable demos.
- **Live:** a real model through OpenRouter, for honest results. About 680 calls: 200 for the
  agent and 480 for the recheck.

| Check | Target |
|---|---|
| Affected decisions found | 80 of 80 |
| Offline: decisions reported as `changed` | Exactly the 31 |
| Live: right among those marked `changed` or `unchanged` | At least 95% |
| Live: sent to a person as `uncertain`, `unreproducible` or `failed` | Under 10% |

The live targets are goals, not predictions. If they're missed, that is the most important
thing the demo can teach.

## 10. Build order

All five steps are done; the live run is next.

1. **Sources:** versions, passages, comparing.
2. **Decisions:** logging, with retries and conflicts.
3. **Recall:** finding affected decisions.
4. **Replay:** both arms, results, the queue.
5. **Demo:** the script, then a simple results page.

Each step can be merged and tested alone. After step 3 there is already something to show
potential customers.

## 11. Open questions

1. Will customers send full inputs and outputs, or do they need to keep them and replay in
   their own systems?
2. How often do real agents make decisions in one call? Multi-step runs need a different replay.
3. Is the `fix` list enough, or is it only useful if it opens a ticket somewhere?
4. How does this compare in practice with ZizkaDB, the closest open-source project found? It
   hasn't been tried yet.
