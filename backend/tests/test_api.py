"""The HTTP app end to end, with the model and embedder swapped out."""
import importlib
import sys

import pytest
from fastapi.testclient import TestClient as _Client

from altbrain.llm import Reply, ScriptedLLM, ToolCall


def TestClient(app, **kw):
    return _Client(app, headers={"Authorization": "Bearer t0ken"}, **kw)


@pytest.fixture
def app(monkeypatch, tmp_path, embedder):
    import altbrain.embeddings as emb
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("APP_TOKEN", "t0ken")
    import altbrain
    import altbrain.corpus as corpus
    monkeypatch.setattr(altbrain, "DATA_DIR", tmp_path)
    monkeypatch.setattr(emb, "make_embedder", lambda *a, **k: embedder)
    client = corpus.persistent_client(tmp_path / "chroma")
    monkeypatch.setattr(corpus, "persistent_client", lambda *a: client)
    for m in ("main", "pka_core"):
        sys.modules.pop(m, None)
    main = importlib.import_module("main")
    main.limiter.enabled = False

    async def fake_answer(query, persistent_context, temp_context=None):
        yield " | ".join(c["source"] for c in persistent_context)
    monkeypatch.setattr(main.router, "synthesize_answer", fake_answer)
    return main


def upload(c, name, text, collection="academic"):
    return c.post("/ingest", files={"file": (name, text)}, data={"collection": collection})


def test_upload_ask_replace_delete(app):
    c = TestClient(app.app)
    assert upload(c, "notes.md", "## Exam\n\nThe viva is on Friday").json()["chunks"] == 1
    assert upload(c, "notes.md", "## Exam\n\nThe viva moved to Monday").status_code == 200
    docs = c.get("/documents/academic").json()["documents"]
    assert [d["filename"] for d in docs] == ["notes.md"]
    # v1 raised AttributeError here on every search that found something
    assert c.post("/ask", json={"query": "viva", "collections": ["academic"]}).text == "notes.md > Exam"
    assert c.delete("/documents/academic", params={"filename": "notes.md"}).status_code == 200
    assert c.post("/ask", json={"query": "viva", "collections": ["academic"]}).text == ""
    assert c.delete("/documents/academic", params={"filename": "notes.md"}).status_code == 404


def test_delete_only_touches_its_own_collection(app):
    c = TestClient(app.app)
    upload(c, "same.md", "one", "academic")
    upload(c, "same.md", "two", "mba")
    c.delete("/documents/academic", params={"filename": "same.md"})
    assert len(c.get("/documents/mba").json()["documents"]) == 1


def test_diagnose_endpoint(app):
    args = dict(root_cause="unclear", fix_steps=[], log_ids=[], citations=[], needs_human=True)
    app.oncall._llm = ScriptedLLM([Reply(tool_calls=[ToolCall("1", "submit_diagnosis", args)])])
    app.oncall._tools = object()   # not used by this script
    r = TestClient(app.app).post("/diagnose", json={"alert": "orders-gold failed"})
    assert r.status_code == 200 and r.json()["needs_human"] is True
    assert TestClient(app.app).post("/diagnose", json={"alert": ""}).status_code == 422


DATA_ROUTES = [("GET", "/collections"), ("POST", "/collections"), ("DELETE", "/collections/mba"), ("POST", "/ingest"),
               ("POST", "/ask"), ("POST", "/diagnose"), ("GET", "/documents/mba"), ("DELETE", "/documents/mba?filename=x")]


def test_every_route_but_health_needs_the_token(app, monkeypatch):
    anon = _Client(app.app)
    covered = {(m, r.path) for r in app.app.routes for m in getattr(r, "methods", []) if m != "HEAD"}
    docs = {"/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc", "/"}
    assert len({c for c in covered if c[1] not in docs}) == len(DATA_ROUTES)   # a new route must be added above
    for method, path in DATA_ROUTES:
        assert anon.request(method, path).status_code == 401, path
        assert anon.request(method, path, headers={"Authorization": "Bearer nope"}).status_code == 401
    assert anon.get("/").status_code == 200
    monkeypatch.delenv("APP_TOKEN")
    assert anon.get("/collections").status_code == 503                         # remote caller, no token configured
    assert _Client(app.app, client=("127.0.0.1", 1)).get("/collections").status_code == 200


def test_docx_headings_and_tables_are_indexed(app, tmp_path):
    import docx
    d = docx.Document()
    d.add_heading("Exam plan", 1)
    d.add_paragraph("The viva is on Friday.")
    table = d.add_table(1, 2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Room", "B12"
    d.save(tmp_path / "plan.docx")
    c = TestClient(app.app)
    r = c.post("/ingest", files={"file": ("plan.docx", (tmp_path / "plan.docx").read_bytes())}, data={"collection": "academic"})
    assert r.status_code == 200, r.text
    hit = app.pka.search_multi_collection("viva room B12", ["academic"])[0]
    assert "Friday" in hit["content"] and "| Room | B12 |" in hit["content"]


def test_answer_failure_is_visible_to_the_reader(app, monkeypatch):
    async def broken(*a, **k):
        yield "Partial"
        raise RuntimeError("api down")
    monkeypatch.setattr(app.router, "synthesize_answer", broken)
    text = TestClient(app.app).post("/ask", json={"query": "x", "collections": []}).text
    assert text.startswith("Partial") and "server error" in text


def test_only_google_doc_links_are_fetched(app):
    get_id = app.gdoc_fetcher.extract_doc_id
    good = "a" * 30
    assert get_id(f"https://docs.google.com/document/d/{good}/edit") == good
    for bad in (f"http://evil.com/document/d/{good}", f"https://evil.com/?id={good}", f"https://docs.google.com.evil.com/document/d/{good}"):
        assert get_id(bad) is None
    assert TestClient(app.app).post("/ask", json={"query": "x", "collections": [], "gdoc_links": ["http://localhost"]}).status_code == 400
