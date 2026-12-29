"""Decision recall on a real Postgres; only OpenRouter's HTTP API is faked."""
import asyncio
import json
import re
from collections import Counter

import httpx
import psycopg
import pytest
from fastapi import Header
from fastapi.testclient import TestClient

from inferag.agents.openrouter_client import OpenRouterClient
from inferag.api import app as app_module, auth
from inferag.api.routes import recall as routes
from inferag.recall.passages import compare, split_passages
from inferag.recall.replay import check_output, classify
from inferag.recall.service import RecallService
from inferag.storage.recall_store import RecallStore
from tests.test_documents import DATABASE_URL

POLICY = "# Refunds\n\nRefunds are allowed within {} days.\n\n# Shipping\n\nShipping costs $6."
SCHEMA = {"type": "object", "properties": {"approved": {"type": "boolean"}},
          "required": ["approved"]}


class Model:
    """Approves refunds inside the window it is shown, unless `answer` is replaced."""

    def __init__(self):
        self.requests = []
        self.answer = self.follow_policy

    @staticmethod
    def follow_policy(prompt):
        window = re.search(r"within (\d+) days", prompt)
        days = json.loads(prompt.split("Case:\n\n")[1])["days"]
        allowed = window and days <= int(window[1]) and "No refunds" not in prompt
        return json.dumps({"approved": bool(allowed)})

    def handle(self, request):
        body = json.loads(request.content)
        self.requests.append(body)
        content = self.answer(body["messages"][-1]["content"])
        if isinstance(content, httpx.Response):
            return content
        return httpx.Response(200, json={
            "model": "some/model-0101", "provider": "P",
            "choices": [{"message": {"content": content}}],
        })


@pytest.fixture
def env(monkeypatch):
    with psycopg.connect(DATABASE_URL) as db:
        db.execute("DROP SCHEMA IF EXISTS inferag CASCADE")
    model = Model()
    llm = OpenRouterClient("key", "default/model")
    llm.session = httpx.AsyncClient(transport=httpx.MockTransport(model.handle))
    monkeypatch.setattr(routes, "recall_service", RecallService(llm, RecallStore(DATABASE_URL)))

    def user(x_user: str = Header("alice")):
        return x_user
    monkeypatch.setitem(app_module.app.dependency_overrides, routes.recall_user, user)
    return TestClient(app_module.app), model


def sql(query, *args):
    with psycopg.connect(DATABASE_URL) as db:
        return db.execute(query, args).rowcount


def add_version(client, content, date="2026-01-01", key="policy", **options):
    response = client.post(f"/sources/{key}/versions", json={
        "content": content, "effective_from": f"{date}T00:00:00Z"}, **options)
    assert response.status_code == 201, response.text
    return response.json()


def decision(external_id, evidence, days=45, approved=True, date="2026-05-01", **changes):
    return {
        "external_id": external_id, "agent": "a", "action": "refund", "model": "some/model",
        "instructions": "Decide.", "input": {"days": days}, "output_schema": SCHEMA,
        "output": {"approved": approved}, "compare_fields": ["approved"],
        "evidence": evidence, "occurred_at": f"{date}T00:00:00Z", **changes,
    }


def log(client, *decisions, **options):
    response = client.post("/decisions", json={"decisions": decisions}, **options)
    assert response.status_code == 200, response.text
    return response.json()["results"]


def recall(client, **options):
    response = client.post("/recalls", json={"source": "policy", "reason": "test", **options})
    assert response.status_code == 201, response.text
    return response.json()


def replay(client, recall_id, **options):
    while True:
        step = client.post(f"/recalls/{recall_id}/replay", json={"limit": 10, **options}).json()
        if not step["remaining"]:
            break
        assert step["processed"]
    return results(client, recall_id)


def results(client, recall_id, field="status"):
    items = client.get(f"/recalls/{recall_id}/items").json()["items"]
    return {i["external_id"]: i[field] for i in items}


def test_changed_policy(env):
    client, model = env
    refunds, shipping = [p["id"] for p in add_version(client, POLICY.format(60))["passages"]]
    log(client,
        decision("early", [refunds], date="2026-03-01"),
        decision("45 days", [refunds, shipping]),
        decision("10 days", [refunds], days=10),
        decision("bought early", [refunds], as_of="2026-03-01T00:00:00Z"),
        decision("shipping", [shipping]))
    add_version(client, POLICY.format(30), "2026-04-01")

    found = recall(client)
    assert (found["decisions"], found["saw_changed"], found["direct"], found["possible"],
            found["model_calls"]) == (5, 4, 2, 0, 12)
    assert model.requests == []
    assert replay(client, found["id"]) == {"45 days": "changed", "10 days": "unchanged"}

    assert len(model.requests) == 12
    for request in model.requests:
        assert request["model"] == "some/model"
        assert "tools" not in request and "plugins" not in request

    items = client.get(f"/recalls/{found['id']}/items?status=changed").json()["items"]
    item = client.get(f"/recalls/{found['id']}/items/{items[0]['decision_id']}").json()
    assert item["new_output"] == {"approved": False}
    assert [(c["old"]["content"], c["new"]["content"]) for c in item["changes"]] == [
        ("Refunds are allowed within 60 days.", "Refunds are allowed within 30 days.")]
    assert Counter((r["arm"], r["output"]["approved"], r["model"]) for r in item["runs"]) == {
        ("old", True, "some/model-0101"): 3, ("new", False, "some/model-0101"): 3}


def test_backdated_correction_reaches_earlier_decisions(env):
    client, _ = env
    refunds = add_version(client, POLICY.format(60))["passages"][0]["id"]
    log(client, decision("early", [refunds], date="2026-03-01"))
    add_version(client, POLICY.format(30), "2026-01-01")
    assert replay(client, recall(client)["id"]) == {"early": "changed"}


def test_retracted_versions(env):
    client, model = env
    add_version(client, POLICY.format(30))
    fake = add_version(client, POLICY.format(900), "2026-02-01")["passages"][0]["id"]
    log(client, decision("fooled", [fake]))
    assert recall(client)["direct"] == 0

    assert client.post("/sources/policy/versions/2/retract").status_code == 204
    assert replay(client, recall(client)["id"]) == {"fooled": "changed"}

    # With no valid version left, the evidence is taken away.
    client.post("/sources/policy/versions/1/retract")
    model.requests.clear()
    last = recall(client)
    assert (last["saw_changed"], last["direct"]) == (1, 1)
    assert replay(client, last["id"]) == {"fooled": "changed"}
    assert sum("Sources:\n\nNone" in r["messages"][1]["content"] for r in model.requests) == 3
    assert client.post("/sources/policy/versions/9/retract").status_code == 404


def test_added_rule_is_possible_and_opt_in(env):
    client, _ = env
    refunds = add_version(client, POLICY.format(60))["passages"][0]["id"]
    log(client, decision("sale", [refunds]))
    add_version(client, POLICY.format(60) + "\n\n# Sales\n\nNo refunds on sale items.")
    found = recall(client)
    assert (found["direct"], found["possible"], found["model_calls_possible"]) == (0, 1, 6)
    assert replay(client, found["id"]) == {"sale": "pending"}
    assert replay(client, found["id"], include_possible=True) == {"sale": "changed"}


def test_settled_decisions_are_not_found_again(env):
    client, _ = env
    refunds = add_version(client, POLICY.format(60))["passages"][0]["id"]
    ids = [r["id"] for r in log(client, decision("a", [refunds]), decision("b", [refunds], 10))]
    add_version(client, POLICY.format(30))
    first = recall(client)["id"]
    review = f"/recalls/{first}/items/{ids[0]}/review"
    assert client.post(review, json={"verdict": "fix"}).status_code == 409
    replay(client, first)
    assert recall(client)["direct"] == 1  # "b" is unchanged, "a" waits for a person
    assert client.post(review, json={"verdict": "fix", "note": "x"}).status_code == 204
    assert results(client, first, "verdict") == {"a": "fix", "b": None}
    assert client.get(f"/recalls/{first}").json()["counts"] == {
        "match": {"direct": 2}, "status": {"changed": 1, "unchanged": 1}, "verdict": {"fix": 1}}
    assert recall(client)["direct"] == 0

    add_version(client, POLICY.format(20))  # a newer version opens the question again
    assert recall(client)["direct"] == 2


def test_unsure_results(env):
    client, model = env
    refunds = add_version(client, POLICY.format(60))["passages"][0]["id"]
    log(client, decision("a", [refunds]))
    add_version(client, POLICY.format(30))

    model.answer = lambda prompt: '{"approved": false}'
    assert replay(client, recall(client)["id"]) == {"a": "unreproducible"}

    flips = iter([True, False, True])
    model.answer = lambda prompt: json.dumps(
        {"approved": True if "60 days" in prompt else next(flips)})
    assert replay(client, recall(client)["id"]) == {"a": "uncertain"}


@pytest.mark.parametrize("answer, reason", [
    ("Sure!", "JSON"), ('{"approved": "yes"}', "output_schema"),
    (httpx.Response(404, json={"error": {"message": "No such model"}}), "No such model"),
])
def test_failures_go_to_a_person_after_three_attempts(env, answer, reason):
    client, model = env
    refunds = add_version(client, POLICY.format(60))["passages"][0]["id"]
    log(client, decision("a", [refunds]))
    add_version(client, POLICY.format(30))
    model.answer = lambda prompt: answer
    found = recall(client)["id"]
    for left in (1, 1, 0):
        step = client.post(f"/recalls/{found}/replay", json={}).json()
        assert step == {"processed": 1, "remaining": left}
    assert results(client, found) == {"a": "failed"}
    assert reason in results(client, found, "error")["a"]


def test_workers_do_not_share_items_and_late_results_are_refused(env):
    client, _ = env
    refunds = add_version(client, POLICY.format(60))["passages"][0]["id"]
    log(client, *(decision(str(i), [refunds]) for i in range(30)))
    add_version(client, POLICY.format(30))
    found = recall(client)["id"]
    store = RecallStore(DATABASE_URL)

    async def scenario():
        claims = await asyncio.gather(*(store.claim("alice", found, 10, False) for _ in range(4)))
        items = [i for _, claimed in claims for i in claimed]
        assert len(items) == len(set(items)) == 30
        assert all(len(claimed) <= 10 for _, claimed in claims)

        sql("UPDATE inferag.recall_items SET leased_until = now() - interval '1 second'")
        late_token, late_items = next(c for c in claims if c[1])
        token, again = await store.claim("alice", found, 30, False)
        assert len(again) == 30
        item = late_items[0]
        assert not await store.finish("alice", found, item, late_token, "changed", {}, [])
        await store.fail("alice", found, item, late_token, "late")
        assert await store.finish("alice", found, item, token, "unchanged", {}, [])

        # Whoever dies on the third attempt leaves a failure, not an item stuck forever.
        for _ in range(2):
            sql("UPDATE inferag.recall_items SET leased_until = now() - interval '1 second'")
            await store.claim("alice", found, 30, False)
        assert await store.remaining("alice", found, False) == 0
    asyncio.run(scenario())
    assert Counter(results(client, found).values()) == {"failed": 29, "unchanged": 1}


def test_logging_decisions(env):
    client, _ = env
    refunds = add_version(client, POLICY.format(60))["passages"][0]["id"]
    good = decision("a", [refunds])
    entries = log(
        client, good, good, {**good, "input": {"days": 1}},
        decision("b", [999]), decision("c", [refunds, refunds]),
        decision("d", [refunds], output={"approved": "yes"}),
        decision("e", [refunds], compare_fields=["other"]),
        decision("f", [refunds], output_schema={"$ref": "http://127.0.0.1:1/x"}),
    )
    assert [r["status"] for r in entries] == ["created", "duplicate", "conflict"] + ["invalid"] * 5
    saved = client.get(f"/decisions/{entries[0]['id']}").json()
    assert saved["as_of"] == saved["occurred_at"]
    assert saved["evidence"][0]["source"] == "policy"
    assert client.post("/decisions", json={"decisions": [decision("g", [])]}).status_code == 422

    add_version(client, POLICY.format(30))
    found = recall(client)["id"]
    assert client.delete(f"/decisions/{entries[0]['id']}").status_code == 204
    assert client.get(f"/decisions/{entries[0]['id']}").status_code == 404
    assert results(client, found) == {}


def test_versions(env):
    client, _ = env
    first = add_version(client, POLICY.format(60))
    assert add_version(client, POLICY.format(60)) == first
    assert add_version(client, POLICY.format(60), "2026-02-01")["number"] == 2
    assert [v["number"] for v in client.get("/sources/policy").json()["versions"]] == [1, 2]
    for bad in ({"content": "# Only a heading", "effective_from": "2026-01-01T00:00:00Z"},
                {"content": "No time zone", "effective_from": "2026-01-01T00:00:00"}):
        assert client.post("/sources/policy/versions", json=bad).status_code == 422
    assert client.post("/recalls", json={"source": "x", "reason": "x"}).status_code == 404


def test_owners_are_separate(env):
    client, _ = env
    bob = {"headers": {"X-User": "bob"}}
    refunds = add_version(client, POLICY.format(60))["passages"][0]["id"]
    entry = log(client, decision("a", [refunds]))[0]["id"]
    add_version(client, POLICY.format(30))
    found = recall(client)["id"]
    replay(client, found)

    assert log(client, decision("a", [refunds]), **bob)[0]["status"] == "invalid"
    for method, path, body in [
        ("GET", "/sources/policy", None), ("POST", "/sources/policy/versions/1/retract", None),
        ("GET", f"/decisions/{entry}", None), ("DELETE", f"/decisions/{entry}", None),
        ("POST", "/recalls", {"source": "policy", "reason": "x"}),
        ("GET", f"/recalls/{found}", None), ("GET", f"/recalls/{found}/items", None),
        ("GET", f"/recalls/{found}/items/{entry}", None),
        ("POST", f"/recalls/{found}/replay", {}),
        ("POST", f"/recalls/{found}/items/{entry}/review", {"verdict": "fix"}),
    ]:
        assert client.request(method, path, json=body, **bob).status_code == 404, path
    assert results(client, found) == {"a": "changed"}


def test_login_is_required(env, monkeypatch):
    client, _ = env
    app_module.app.dependency_overrides.clear()
    monkeypatch.setattr(auth, "jwks_client", object())
    monkeypatch.setattr(auth, "AUTH_DISABLED", False)
    assert client.get("/sources/policy").status_code == 401
    monkeypatch.setattr(auth, "AUTH_DISABLED", True)
    session = {"X-Session-Id": "7f9c1c1e-1111-4222-8333-444455556666"}
    assert client.get("/sources/policy", headers=session).status_code == 403


def passages(text):
    return [{"id": i, **p} for i, p in enumerate(split_passages(text))]


@pytest.mark.parametrize("old, new, expected", [
    ("One rule here.\n\nTwo.", "Two.\n\nOne rule\nhere.", []),
    ("Same.\n\nSame.", "Same.", [(1, None)]),
    ("Refunds within 60 days.", "Refunds within 30 days.\n\nNew thing!", [(0, 0), (None, 1)]),
    ("Refunds within 60 days.", "Completely different text", [(0, None), (None, 0)]),
    ("# A\n\n30 days.", "# B\n\n30 days.", [(0, 0)]),
    ("# A\nLimit is 10.\n# B\nLimit is 10.", "# A\nLimit is 11.\n# B\nLimit is 12.",
     [(0, 0), (1, 1)]),
])
def test_compare(old, new, expected):
    assert compare(passages(old), passages(new)) == expected


def test_classify_only_looks_at_chosen_fields():
    recorded = {"ok": True, "why": "a"}
    same = [{"ok": True, "why": "b"}, {"ok": True, "why": "c"}]
    assert classify(recorded, same, same, ["ok"])[0] == "unchanged"
    assert classify(recorded, same, [{"ok": False}] * 2, ["ok"]) == ("changed", {"ok": False})


def test_schemas_cannot_fetch_urls():
    with pytest.raises(ValueError):
        check_output({"$ref": "https://example.com/schema"}, {})


def test_demo(monkeypatch):
    from demo import agent, check
    monkeypatch.setattr(agent, "DATABASE_URL", DATABASE_URL)
    with psycopg.connect(DATABASE_URL) as db:
        db.execute("DROP SCHEMA IF EXISTS inferag CASCADE")
    assert asyncio.run(check.check(live=False))
