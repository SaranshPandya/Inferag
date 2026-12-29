# Decision recall: architecture

Status: the first version and a demo are built, but it hasn't run with a real model yet.
[technical-design.md](technical-design.md) has the
terms, tables, algorithms and API this document refers to.

## 1. Overview

Inferag sits beside a customer's agent, not in its path. The agent keeps its own model, tools
and memory. It tells Inferag what it decided and which passages it saw. When a source changes,
Inferag finds the affected decisions and rechecks them.

```mermaid
flowchart LR
    subgraph customer[Customer's systems]
        agent[AI agent]
        policy[Policies and memories]
        reviewer[Reviewer]
    end
    subgraph inferag[Inferag]
        api[API on Vercel]
        db[(Postgres)]
    end
    llm[OpenRouter]

    agent -- decisions and evidence --> api
    policy -- new versions --> api
    reviewer -- recalls and reviews --> api
    api <--> db
    api -- replays, no tools --> llm
```

### What shapes the design

1. **Never break the agent.** If Inferag is down, the agent carries on.
2. **Never repeat an action.** Rechecking must not send, pay or change anything.
3. **Don't miss silently.** Anything not checked or not certain is shown as such.
4. **Keep history fixed.** What an agent saw can't be edited afterwards.
5. **Stay small.** One service and one database, as today.

## 2. Components

```mermaid
flowchart TB
    routes[api/routes/recall.py<br/>login, validation] --> service[recall/service.py<br/>order of steps]
    service --> passages[recall/passages.py<br/>split and compare]
    service --> replay[recall/replay.py<br/>prompts and results]
    service --> store[storage/recall_store.py<br/>SQL]
    replay --> client[agents/openrouter_client.py]
    store --> database[storage/database.py<br/>connections, schema]
    docs[storage/document_store.py<br/>existing] --> database
```

`passages.py` and the result rules in `replay.py` are plain functions, so the logic that decides
what a user sees can be tested without a database or model. All SQL stays in the stores. The
existing upload and question endpoints keep working unchanged.

## 3. Main flows

### Logging a decision

```mermaid
sequenceDiagram
    participant A as Agent
    participant I as Inferag
    participant P as Postgres
    A->>I: GET /sources/refund-policy (cached by the agent)
    I-->>A: passages with ids
    A->>A: Decide, then act
    A-)I: POST /decisions, in the background
    I->>P: Save decision and evidence together
    I-->>A: created, duplicate, conflict or invalid
```

The agent queues decisions and retries them with the same `external_id`, so retries are safe.
Decisions that never arrive can't be recalled. Customers should compare Inferag's count with
their own; a client library should later do this for them.

### Recalling

```mermaid
sequenceDiagram
    participant U as Reviewer
    participant I as Inferag
    participant P as Postgres
    participant M as Model
    U->>I: Add the corrected version
    U->>I: POST /recalls
    I->>P: Find outdated decisions
    I-->>U: 80 affected, 480 model calls
    loop Until none remain
        U->>I: POST /recalls/5/replay
        I->>P: Claim a few items, commit
        I->>M: Replay with old and new evidence
        I->>P: Save results if the claim is still held
        I-->>U: processed, remaining
    end
    U->>I: Review the 31 that would change
```

Finding affected decisions is free of model calls, so the reviewer sees the size and cost
before spending anything.

### Life of a recall item

```mermaid
stateDiagram-v2
    [*] --> pending
    pending --> unchanged
    pending --> changed
    pending --> uncertain
    pending --> unreproducible
    pending --> failed: 3 failed attempts
    unchanged --> [*]
    changed --> reviewed
    uncertain --> reviewed
    unreproducible --> reviewed
    failed --> reviewed
    reviewed --> [*]: fix or keep
```

"Reviewed" isn't a status of its own: it means `verdict` is set. The replay result is kept.

## 4. Deployment

| Part | First version | Later, if customers need it |
|---|---|---|
| API | Existing FastAPI app on Vercel | The existing Docker image in the customer's cloud |
| Database | Existing Postgres | The customer's own Postgres |
| Replay work | Repeated short requests | The same claim query in a scheduled job or worker |
| Models | OpenRouter | The customer's own model endpoint |

A `replay` request must finish within Vercel's time limit, which depends on the plan. One item
needs six calls, run in parallel, so the batch size and model timeout must be set together. A
lease lasts 5 minutes; one request must never run longer than that.

New tables are created on first use, as now. That is fine for adding tables but not for
changing them, so a migration tool is needed before the first customer's data goes in.

## 5. Security and privacy

Decisions can contain customer data, which makes this more sensitive than Inferag is today.

| Risk | Answer |
|---|---|
| One owner sees another's data | `owner_id` in every query and every foreign key; tests for each endpoint |
| Replay repeats an action | No tools are ever sent; replay has no other way to reach outside |
| A poisoned source steers a replay | It can sway the answer but not act; the output must match the schema and a person reviews changes |
| Anyone can write with login off | The recall endpoints refuse every request when `AUTH_DISABLED=true` |
| Personal data reaches a model provider | Replays go to OpenRouter; say so clearly, and offer the customer's own endpoint later |
| Sensitive data in logs | Log ids and counts, never inputs, outputs or passages |
| Runaway cost | Call count shown first, small batches, at most 5 runs per arm |

**Not ready for real customer data.** The first version can erase decisions but not sources, has
no retention limits, and uses personal logins rather than keys for agents. It also isn't
tamper-proof: someone with database access can change history. Don't describe it as an audit log
until that is solved.

## 6. When things fail

| Failure | What happens |
|---|---|
| Inferag is down | The agent carries on and retries its log later |
| The same decision is sent twice | Reported as `duplicate`, saved once |
| A replay request dies | Its items can be claimed again after 5 minutes |
| A slow worker finishes late | Its result is refused, because its claim has passed on |
| The original model is retired | The item becomes `failed` and goes to a person; no silent substitute |
| Another version arrives mid-recall | The recall carries on with the versions it started with; run another |

## 7. Limits

- **Seen isn't used.** Evidence shows what the model was given, not what it relied on. Tracing
  therefore finds too many rather than too few, and replay narrows them down.
- **New sources find nothing.** An addition to a known source is caught as `possible`. A brand
  new source has no past decisions linked to it.
- **Different evidence might have been fetched.** Replay swaps passages in the original list. It
  doesn't rerun the agent's own search.
- **Models drift.** A provider can change a model under the same name. The old arm often reveals
  this as `unreproducible`, but not always.

## 8. Growth

In a quick test, tracing 100,000 decisions took 1 to 3 seconds, so model calls will be the
bottleneck long before Postgres. In order of likely need:

1. A worker that runs many replays at once, using the same claim query.
2. Fewer runs for low-risk actions, chosen by the customer.
3. Partitioning decisions by month, which also makes retention limits easy.

A graph database isn't needed: today every path is source, passage, decision. When agents write
facts derived from other facts, a table of links and a recursive query come first.

## 9. Decisions and alternatives

| Decision | Instead of | Why | Cost |
|---|---|---|---|
| Work beside existing memory tools | Building another one | Customers don't have to replace anything | Depends on them sending evidence |
| New tables | Extending `documents` | Those overwrite, and overlapping chunks compare badly | Two ways to store text for now |
| Dates decide which rules applied | Flagging every use of an old version | Decisions that were right at the time aren't flagged | Users must enter the right date |
| Replay old and new evidence | Replaying only the new | Separates a real change from model noise | Twice the calls |
| Compare chosen fields | Asking a model whether answers match | Repeatable and explainable | Only works for structured decisions |
| Postgres as the queue | A queue service | Nothing new to run | The caller must keep asking for more |
| A person confirms each fix | Automatic correction | Replays are evidence, not proof | Slower for large recalls |

## 10. After the first version

Only what pilot customers ask for, but the likely order is:

1. Organizations, roles and API keys for agents.
2. Erasing sources, retention limits and migrations.
3. A Python client library that logs decisions in the background.
4. Replays inside the customer's own systems.
5. Facts derived from other facts, then multi-step agent runs.
6. Connectors that notice changed documents by themselves.
