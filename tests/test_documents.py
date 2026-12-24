"""End-to-end API tests; only Ollama and SearXNG's HTTP endpoints are faked."""
import io
import json
import re

import httpx
import pytest
from docx import Document
from fastapi.testclient import TestClient

from inferag.agents.ollama_client import OllamaClient
from inferag.api import app as app_module
from inferag.core.inferag_service import InferagService
from inferag.extraction.chunker import chunk_text
from inferag.search.engines.searxng_engine import SearXNGEngine
from inferag.storage.document_store import DocumentStore

VOCABULARY = ["refund", "days", "whale", "ocean", "revenue"]


@pytest.fixture
def env(tmp_path, monkeypatch):
    calls = []

    def handler(request):
        path = request.url.path
        body = json.loads(request.content) if request.content else {}
        calls.append((path, body))
        if path == "/api/embed":
            return httpx.Response(200, json={"embeddings": [
                [0.01] + [float(len(re.findall(word, text.lower()))) for word in VOCABULARY]
                for text in body["input"]
            ]})
        if path == "/api/generate":
            return httpx.Response(200, json={"response": "One?\nTwo?\nThree?"})
        return httpx.Response(200, json={"results": [
            {"url": "https://example.com", "title": "Web", "content": "web content"}
        ]})

    def session():
        return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    llm = OllamaClient("http://ollama", embed_model="nomic-embed-text")
    llm.session = session()
    engine = SearXNGEngine("http://searxng")
    engine.session = session()
    service = InferagService(engine, llm, DocumentStore(str(tmp_path / "docs.db")))
    monkeypatch.setattr(app_module, "inferag_service", service)
    return TestClient(app_module.app), service, calls


def upload(client, *files):
    return client.post("/documents", files=[("files", f) for f in files])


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

    assert "/search" not in [path for path, _ in calls]
    prompt = next(body["prompt"] for path, body in calls if path == "/api/generate")
    assert "[1] Uploaded document: policy.txt\nRefund within 30 days." in prompt


def test_web_search_toggle_adds_web_results(env):
    client, _, calls = env
    upload(client, ("policy.txt", b"Refund within 30 days."))
    data = client.post("/qna", json={"query": "refund", "web_search": True}).json()
    assert [r["source"] for r in data["results"]] == ["document", "web"]
    prompt = next(body["prompt"] for path, body in calls if path == "/api/generate")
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
