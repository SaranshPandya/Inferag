"""End-to-end API tests on a real Postgres; only OpenRouter's HTTP API is faked."""
import io
import json
import os
import re
import time
from uuid import uuid4

import httpx
import jwt
import psycopg
import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from docx import Document
from fastapi.testclient import TestClient

from inferag.agents.openrouter_client import OpenRouterClient
from inferag.api import app as app_module, auth
from inferag.core.inferag_service import InferagService
from inferag.extraction.chunker import chunk_text
from inferag.storage.document_store import DocumentStore

DATABASE_URL = os.getenv(
    "TEST_DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/postgres"
)
ISSUER = "https://project.supabase.co/auth/v1"
KEY = ec.generate_private_key(ec.SECP256R1())
VOCABULARY = ["refund", "days", "whale", "ocean", "revenue"]


def token(user="alice", key=KEY, **claims):
    return jwt.encode(
        {"sub": user, "aud": "authenticated", "iss": ISSUER, "exp": time.time() + 60, **claims},
        key, algorithm="ES256", headers={"kid": "k1"},
    )


@pytest.fixture
def env(monkeypatch):
    with psycopg.connect(DATABASE_URL) as db:
        db.execute("DROP SCHEMA IF EXISTS inferag CASCADE")
    calls = []

    def handler(request):
        path = request.url.path
        body = json.loads(request.content)
        assert request.headers["authorization"] == "Bearer key"
        if path == "/api/v1/embeddings":
            calls.append(("embed", body))
            return httpx.Response(200, json={"data": [
                {"index": i, "embedding": [0.01] + [
                    float(len(re.findall(word, text.lower()))) for word in VOCABULARY
                ]}
                for i, text in enumerate(body["input"])
            ][::-1]})
        if body.get("stream"):
            calls.append(("stream", body))
            chunks = [{"choices": [{"delta": {"content": text}}]} for text in ("Thirty ", "days [1].")]
            lines = [": OPENROUTER PROCESSING"] + [f"data: {json.dumps(c)}" for c in chunks]
            return httpx.Response(200, text="\n\n".join(lines + ["data: [DONE]", ""]))
        message = {"content": "One?\nTwo?\nThree?"}
        if body.get("tools"):
            calls.append(("web", body))
            citation = {"url": "https://example.com", "title": "Web", "content": "web content"}
            message["annotations"] = [{"type": "url_citation", "url_citation": citation}] * 2
        else:
            calls.append(("chat", body))
        return httpx.Response(200, json={"choices": [{"message": message}]})

    llm = OpenRouterClient("key", "some/model", "some/embed-model")
    llm.session = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    service = InferagService(llm_client=llm, document_store=DocumentStore(DATABASE_URL))
    monkeypatch.setattr(app_module, "inferag_service", service)

    jwks = jwt.PyJWKClient(f"{ISSUER}/.well-known/jwks.json")
    jwk = jwt.algorithms.ECAlgorithm.to_jwk(KEY.public_key(), as_dict=True)
    monkeypatch.setattr(jwks, "fetch_data", lambda: {"keys": [{**jwk, "kid": "k1", "use": "sig"}]})
    monkeypatch.setattr(auth, "AUTH_DISABLED", False)
    monkeypatch.setattr(auth, "issuer", ISSUER)
    monkeypatch.setattr(auth, "jwks_client", jwks)

    client = TestClient(app_module.app, headers={"Authorization": f"Bearer {token()}"})
    return client, service, calls


def upload(client, *files):
    return client.post("/documents", files=[("files", f) for f in files])


def first_prompt(calls):
    return next(body["messages"][-1]["content"] for kind, body in calls if kind == "chat")


def test_answers_from_documents_without_web(env):
    client, _, calls = env
    response = upload(client, ("policy.txt", b"Refund within 30 days."),
                      ("sea.md", b"The whale lives in the ocean."))
    assert response.status_code == 200
    assert len(response.json()["documents"]) == 2

    for endpoint in ("/qna", "/search"):
        data = client.post(endpoint, json={"query": "refund policy?"}).json()
        assert data["results"][0]["title"] == "policy.txt"
        assert {r["source"] for r in data["results"]} == {"document"}
        assert data["follow_up_questions"] == ["One?", "Two?", "Three?"]

    assert "web" not in [kind for kind, _ in calls]
    prompt = first_prompt(calls)
    assert "[1] Uploaded document: policy.txt\nRefund within 30 days." in prompt


def test_web_search_toggle_adds_web_results(env):
    client, _, calls = env
    upload(client, ("policy.txt", b"Refund within 30 days."))
    data = client.post("/qna", json={"query": "refund", "web_search": True}).json()
    assert [r["source"] for r in data["results"]] == ["document", "web"]
    prompt = first_prompt(calls)
    assert "[2] Web page: Web (https://example.com)" in prompt


def test_no_documents_does_not_call_llm(env):
    client, _, calls = env
    data = client.post("/qna", json={"query": "hi"}).json()
    assert "No documents" in data["answer"]
    assert calls == []


def test_document_filter_list_and_delete(env):
    client, _, _ = env
    upload(client, ("a.txt", b"refund"), ("b.txt", b"whale"))
    ids = {d["filename"]: d["id"] for d in client.get("/documents").json()}
    data = client.post("/qna", json={"query": "refund", "document_ids": [ids["b.txt"]]}).json()
    assert [r["title"] for r in data["results"]] == ["b.txt"]

    assert client.delete(f"/documents/{ids['a.txt']}").status_code == 204
    assert client.delete(f"/documents/{ids['a.txt']}").status_code == 404
    data = client.post("/qna", json={"query": "refund"}).json()
    assert [r["title"] for r in data["results"]] == ["b.txt"]
    response = client.post("/qna", json={"query": "refund", "document_ids": [ids["a.txt"]]})
    assert response.status_code == 500
    assert "Unknown document ids" in response.json()["detail"]


def test_reupload_replaces(env):
    client, _, _ = env
    upload(client, ("a.txt", b"refund"))
    upload(client, ("a.txt", b"refund"))
    assert len(client.get("/documents").json()) == 1


def test_bad_files_are_reported(env):
    client, _, _ = env
    response = upload(client, ("ok.txt", b"refund"), ("x.exe", b"MZ"), ("bad.pdf", b"nope"),
                      ("empty.txt", b" "))
    assert response.status_code == 200
    assert [e["filename"] for e in response.json()["errors"]] == ["x.exe", "bad.pdf", "empty.txt"]
    assert upload(client, ("x.exe", b"MZ")).status_code == 422


def test_changed_embedding_model_is_an_error(env):
    client, service, _ = env
    upload(client, ("a.txt", b"refund"))
    service.llm_client.embed_model = "other"
    response = client.post("/qna", json={"query": "refund"})
    assert response.status_code == 500
    assert "upload them again: a.txt" in response.json()["detail"]


def test_users_are_separate(env):
    client, _, _ = env
    document_id = upload(client, ("a.txt", b"refund")).json()["documents"][0]["id"]
    bob = {"Authorization": f"Bearer {token('bob')}"}
    assert client.get("/documents", headers=bob).json() == []
    assert client.delete(f"/documents/{document_id}", headers=bob).status_code == 404
    data = client.post("/qna", json={"query": "refund"}, headers=bob).json()
    assert data["results"] == []
    assert len(client.get("/documents").json()) == 1


@pytest.mark.parametrize("bad", [
    None, "junk", token(exp=1), token(aud="other"), token(iss="https://evil"),
    token(key=ec.generate_private_key(ec.SECP256R1())),
    jwt.encode({"sub": "alice"}, "x" * 32, algorithm="HS256", headers={"kid": "k1"}),
])
def test_bad_logins_are_rejected(env, bad):
    client, _, calls = env
    client.headers.pop("Authorization")
    headers = {"Authorization": f"Bearer {bad}"} if bad else {}
    for method, path, body in [
        ("GET", "/documents", None), ("DELETE", "/documents/x", None),
        ("POST", "/qna", {"query": "x"}), ("POST", "/search", {"query": "x"}),
        ("POST", "/qna/stream", {"query": "x"}), ("POST", "/extract", {"urls": []}),
    ]:
        assert client.request(method, path, json=body, headers=headers).status_code == 401
    files = [("files", ("a.txt", b"x"))]
    assert client.post("/documents", files=files, headers=headers).status_code == 401
    assert calls == []


def test_login_off_separates_browsers(env, monkeypatch):
    client, _, _ = env
    monkeypatch.setattr(auth, "AUTH_DISABLED", True)
    client.headers.pop("Authorization")
    assert client.get("/documents").status_code == 400
    assert client.get("/documents", headers={"X-Session-Id": "1"}).status_code == 422

    client.headers["X-Session-Id"] = str(uuid4())
    upload(client, ("a.txt", b"refund"))
    data = client.post("/qna", json={"query": "refund"}).json()
    assert data["results"][0]["title"] == "a.txt"
    assert client.get("/documents", headers={"X-Session-Id": str(uuid4())}).json() == []


def test_browsers_can_read_errors(env, monkeypatch):
    client, service, _ = env
    origin = {"Origin": "https://inferproject.com"}
    service.document_store.database_url = None
    response = client.get("/documents", headers=origin)
    assert (response.status_code, response.json()["detail"]) == (503, "DATABASE_URL is not set")
    assert response.headers["access-control-allow-origin"] == "*"

    monkeypatch.setattr(service, "document_store", None)
    response = client.get("/documents", headers=origin)
    assert (response.status_code, response.json()["detail"]) == (500, "Internal server error")
    assert response.headers["access-control-allow-origin"] == "*"


def test_openrouter_errors_are_reported(env):
    client, service, _ = env
    service.llm_client.session = httpx.AsyncClient(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json={"error": {"code": 402, "message": "No credits"}})
    ))
    response = upload(client, ("a.txt", b"refund"))
    assert response.status_code == 500
    assert "No credits" in response.json()["detail"]


def stream(client, **body):
    response = client.post("/qna/stream", json=body)
    assert response.status_code == 200
    return [json.loads(line) for line in response.text.splitlines()]


def test_stream_sends_sources_then_answer_then_follow_ups(env):
    client, _, calls = env
    upload(client, ("policy.txt", b"Refund within 30 days."))
    events = stream(client, query="refund policy?")
    assert [e["type"] for e in events] == ["sources", "delta", "delta", "done", "follow_ups"]
    assert events[0]["results"][0]["title"] == "policy.txt"
    assert events[1]["text"] + events[2]["text"] == "Thirty days [1]."
    assert events[3]["response_time"] > 0
    assert events[4]["questions"] == ["One?", "Two?", "Three?"]
    # Suggestions are limited to what the sources say.
    assert "Refund within 30 days." in first_prompt(calls)


def test_stream_uses_the_conversation(env):
    client, service, calls = env
    upload(client, ("policy.txt", b"Refund within 30 days."), ("sea.md", b"The whale."))
    calls.clear()
    turns = [{"query": f"q{i}", "answer": f"a{i} [3]."} for i in range(8)]
    stream(client, query="how long is it?", history=turns)

    assert [kind for kind, _ in calls] == ["chat", "embed", "stream", "chat"]
    assert "Latest question: how long is it?" in first_prompt(calls)
    # The rewritten question is searched for, the original one is answered.
    assert calls[1][1]["input"] == ["One?\nTwo?\nThree?"]
    messages = calls[2][1]["messages"]
    assert messages[1:3] == [
        {"role": "user", "content": "q2"}, {"role": "assistant", "content": "a2."}
    ]
    assert len(messages) == 1 + 2 * 6 + 1
    assert messages[-1]["content"].endswith("Question: how long is it?")


def test_stream_without_documents_does_not_call_llm(env):
    client, _, calls = env
    events = stream(client, query="hi")
    assert [e["type"] for e in events] == ["sources", "delta", "done"]
    assert "No documents" in events[1]["text"]
    assert calls == []


@pytest.mark.parametrize("status, body, expected", [
    (402, '{"error": {"message": "No credits"}}', "No credits"),
    (200, 'data: {"choices": [{"delta": {"content": "Thi"}}]}\n\n'
          'data: {"error": {"message": "Overloaded"}, "choices": []}\n\n', "Overloaded"),
    (200, 'data: {"choices": [{"delta": {"content": "Thi"}}]}\n\n', "ended the reply early"),
    (200, "data: [DONE]\n\n", "empty answer"),
])
def test_stream_failures_are_error_events(env, status, body, expected):
    client, service, _ = env
    upload(client, ("a.txt", b"refund"))
    embed = service.llm_client.session._transport.handler
    service.llm_client.session = httpx.AsyncClient(transport=httpx.MockTransport(
        lambda r: embed(r) if "embeddings" in r.url.path else httpx.Response(status, text=body)
    ))
    events = stream(client, query="refund")
    assert events[-1]["type"] == "error"
    assert expected in events[-1]["detail"]
    assert "done" not in [e["type"] for e in events]


@pytest.mark.parametrize("reply, expected", [
    ("1. How long?\n- Who pays?\n\nHere you go", ["How long?", "Who pays?"]),
    ("NONE", []), ("A?\nB?\nC?\nD?", ["A?", "B?", "C?"]),
])
def test_follow_up_replies_are_cleaned(env, monkeypatch, reply, expected):
    client, service, _ = env

    async def chat(*args, **kwargs):
        return {"content": reply}

    upload(client, ("a.txt", b"refund"))
    monkeypatch.setattr(service.llm_client, "chat", chat)
    assert stream(client, query="refund")[-1]["questions"] == expected


def test_docx_and_pdf(env):
    client, _, _ = env
    document = Document()
    document.add_paragraph("Whale facts")
    table = document.add_table(1, 2)
    table.cell(0, 0).text, table.cell(0, 1).text = "ocean", "big"
    buffer = io.BytesIO()
    document.save(buffer)
    response = upload(client, ("w.docx", buffer.getvalue()),
                      ("r.pdf", make_pdf("Intro", "Revenue was 42 million")))
    assert response.json()["errors"] == []

    top = client.post("/qna", json={"query": "revenue"}).json()["results"][0]
    assert (top["title"], top["page"], top["content"]) == ("r.pdf", 2, "Revenue was 42 million")
    top = client.post("/qna", json={"query": "whale ocean"}).json()["results"][0]
    assert top["content"] == "Whale facts\nocean | big"


def make_pdf(*pages):
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    for text in pages:
        page = writer.add_blank_page(300, 300)
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})
        })
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 20 200 Td ({text}) Tj ET".encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


@pytest.mark.parametrize("text", [
    " ".join(f"word{i}" for i in range(2000)),
    "x" * 5000,
    "\n\n".join(f"Paragraph {i}. " + "text " * 50 for i in range(30)),
])
def test_chunker_covers_text_within_size(text):
    chunks = chunk_text(text)
    assert all(0 < len(c) <= 1200 for c in chunks)
    joined = " ".join(chunks)
    assert all(word in joined for word in set(text.split()) if len(word) < 1200)
    assert sum(map(len, chunks)) >= len(text.strip()) * 0.95
