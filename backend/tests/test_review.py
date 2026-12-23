"""One test per bug found in the second review. Each failed before its fix."""
import threading

import pytest

from altbrain.bm25 import BM25
from altbrain.chunking import chunk_document
from altbrain.index import HybridIndex
from tests.test_api import TestClient, app, upload  # noqa: F401


def test_failed_embedding_keeps_the_old_version(client, embedder):
    ix = HybridIndex(client, "docs", embedder)
    ix.add(chunk_document("old text", "a.md"))
    good = embedder.embed_documents
    embedder.embed_documents = lambda t: (_ for _ in ()).throw(TimeoutError())
    with pytest.raises(TimeoutError):
        ix.add(chunk_document("new text", "a.md"))
    embedder.embed_documents = good
    assert [h.body for h in ix.search("text")] == ["old text"]


def test_search_while_uploading_does_not_crash(client, embedder):
    ix = HybridIndex(client, "docs", embedder)
    ix.add(chunk_document("seed text", "seed.md"))
    errors, stop = [], threading.Event()

    def reader():
        while not stop.is_set():
            try:
                ix.search("text")
            except Exception as e:
                errors.append(repr(e))
                return
    threads = [threading.Thread(target=reader) for _ in range(4)]
    [t.start() for t in threads]
    for i in range(60):
        ix.add(chunk_document(f"text {i}", f"f{i % 5}.md"))
    stop.set()
    [t.join() for t in threads]
    assert errors == []


def test_half_built_docs_index_is_repaired(client, embedder, monkeypatch):
    import altbrain.corpus as corpus
    docs = [("a.md", "alpha"), ("b.md", "beta")]
    monkeypatch.setattr(corpus, "load_docs", lambda *a: docs)
    HybridIndex(client, corpus.DOCS_COLLECTION, embedder).add(chunk_document("alpha", "a.md"))  # crashed after one doc
    assert corpus.open_docs_index(client, embedder).coll.count() == 2
    docs[0] = ("a.md", "alpha changed")
    docs.pop()
    ix = corpus.open_docs_index(client, embedder)
    assert [h.body for h in ix.search("alpha")] == ["alpha changed"] and ix.coll.count() == 1


def test_non_english_text_is_searchable():
    assert BM25(["परीक्षा सोमवार को है", "exam on monday"]).search("सोमवार", 1)[0][0] == 0
    assert BM25(["le café fermé", "tea"]).search("café", 1)[0][0] == 0


def test_docs_index_name_is_reserved(app):  # noqa: F811
    c = TestClient(app.app)
    assert c.post("/collections", json={"name": "fabric-docs", "description": "x"}).status_code == 400
    app.pka.chroma_client.get_or_create_collection("fabric-docs", embedding_function=None)
    assert c.delete("/collections/fabric-docs").status_code == 404
    app.pka.chroma_client.get_collection("fabric-docs", embedding_function=None)


@pytest.mark.parametrize("name", ["a", "_ab", "ab_", "x" * 60, "a b c"])
def test_bad_collection_names_get_400(app, name):  # noqa: F811
    assert TestClient(app.app, raise_server_exceptions=False).post(
        "/collections", json={"name": name, "description": ""}).status_code == 400


def test_percent_sign_in_filename_can_be_deleted(app):  # noqa: F811
    c = TestClient(app.app)
    upload(c, "50%25 plan.md", "text")
    assert c.delete("/documents/academic", params={"filename": "50%25 plan.md"}).status_code == 200


def test_uploaded_file_is_not_left_on_disk(app, tmp_path):  # noqa: F811
    c = TestClient(app.app)
    upload(c, "secret.md", "text")
    assert list((tmp_path / "uploads").glob("*")) == []


def test_unreadable_uploads_get_a_clear_4xx(app):  # noqa: F811
    c = TestClient(app.app, raise_server_exceptions=False)
    assert upload(c, "photo.png", "not text").status_code == 415
    assert upload(c, "blank.md", "   ").status_code == 422
    assert upload(c, "x.pdf", "not really a pdf").status_code == 422
    assert upload(c, "a.md", "text", "no-such-collection").status_code == 404


def test_counts_documents_not_chunks(app):  # noqa: F811
    c = TestClient(app.app)
    upload(c, "long.md", "\n\n".join(f"## S{i}\n\n" + "word " * 200 for i in range(6)))
    row = next(r for r in c.get("/collections").json()["collections"] if r["name"] == "academic")
    assert row["document_count"] == 1


def test_changing_the_embedder_is_reported_at_startup(tmp_path, client, embedder):
    from pka_core import MultiCollectionPKA
    MultiCollectionPKA("x", str(tmp_path / "a.db"), client, embedder)
    other = type("Other", (type(embedder),), {"name": "test:other"})()
    with pytest.raises(RuntimeError, match="built with"):
        MultiCollectionPKA("x", str(tmp_path / "a.db"), client, other)


# Second pass: the chunker must never drop text from a user's own file.
def _bodies(text, **kw):
    return "\n".join(c.body for c in chunk_document(text, "n.md", **kw))


def test_note_that_starts_with_a_rule_keeps_its_first_section():
    assert "hello" in _bodies("---\n\nhello\n\n---\nworld")
    assert chunk_document("---\ntitle: Plan\ndate: x\n---\nbody", "n.md")[0].title == "Plan"


def test_next_steps_section_is_kept_in_uploads_but_cut_from_the_docs_corpus():
    note = "## Plan\n\ntext\n\n## Next steps\n\ncall the bank"
    assert "call the bank" in _bodies(note)
    assert "call the bank" not in _bodies(note, skip_boilerplate=True)


def test_heading_only_file_is_not_lost():
    assert "Call Ravi on 5 Jan" in " ".join(c.text for c in chunk_document("# Call Ravi on 5 Jan", "n.md"))


def test_longer_fence_can_hold_a_shorter_one():
    text = "````md\n```\nx\n```\n````"
    assert chunk_document(text, "n.md")[0].body == text


def test_uploads_keep_every_word():
    """Every bundled doc, treated as an upload: no word may go missing, bar known markup lines."""
    import re
    from collections import Counter

    from altbrain.corpus import load_docs
    for source, text in load_docs():
        body = text.split("\n---", 1)[1]
        kept = [ln for ln in body.splitlines() if not re.match(r"^\s*(:::|<!--.*-->\s*$)", ln) and "[!INCLUDE" not in ln]
        words = lambda s: Counter(re.findall(r"\w+", s))
        lost = words("\n".join(kept)) - words("\n".join(c.text for c in chunk_document(text, source)))
        assert not lost, (source, lost.most_common(5))


def test_newer_models_get_no_temperature():
    from altbrain.llm import sampling
    assert sampling("gpt-4o", 0) == {"temperature": 0} and sampling("o4-mini", 0) == {}


def test_notes_written_as_headings_are_kept():
    text = "# Home\n\nfix tap\n\n# Bank\n\n" + "loan papers " * 40 + "\n\n# Travel\n\n## Book train\n## Call hotel\n### Ask for late checkout"
    joined = " ".join(c.text for c in chunk_document(text, "n.md"))
    for words in ("Home", "fix tap", "Bank", "Travel", "Book train", "Call hotel", "Ask for late checkout"):
        assert words in joined, words
    assert [c.heading for c in chunk_document(text, "n.md")] == ["Home", "Travel > Book train"]   # Bank shares Home's chunk
    assert "# Bank" in chunk_document(text, "n.md")[0].body
