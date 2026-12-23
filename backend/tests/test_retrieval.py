import pytest

from altbrain.bm25 import BM25, tokenize
from altbrain.chunking import MAX_CHARS, chunk_document
from altbrain.corpus import load_docs, persistent_client
from altbrain.index import HybridIndex, rrf

DOC = """---
title: Runbook
---
# Runbook

## Error A

%s

```python
# not a heading
x = 1

y = 2
```

## Error B

| code | fix |
|---|---|
| 1 | retry |

## Related content

- [link](x.md)
""" % ("Cause of A. " * 40)


def test_chunks_follow_sections_and_keep_code_whole():
    chunks = chunk_document(DOC, "r.md", skip_boilerplate=True)
    assert [c.heading for c in chunks] == ["Error A", "Error B"]
    assert "# not a heading\nx = 1\n\ny = 2" in chunks[0].body
    assert chunks[0].text.startswith("Runbook > Error A\n\n")
    assert not any("link" in c.body for c in chunks)


def test_no_document_text_is_lost_on_the_real_corpus():
    """Every table row and paragraph word outside skipped noise must land in some chunk."""
    for source, text in load_docs()[::9]:
        joined = "\n".join(c.body for c in chunk_document(text, source))
        for line in text.splitlines():
            if line.startswith("| ") and "---" not in line and "INCLUDE" not in line and len(line) < 1000:
                assert line.strip() in joined, (source, line)


def test_oversized_table_repeats_its_header_and_single_long_line_is_split():
    table = "| a | b |\n|---|---|\n" + "\n".join(f"| {i} | {'x' * 50} |" for i in range(100))
    parts = chunk_document("## T\n\n" + table, "t.md")
    assert len(parts) > 1 and all(p.body.startswith("| a | b |\n|---|---|") for p in parts)
    assert all(len(c.body) <= MAX_CHARS + 50 for c in chunk_document("z" * 10_000, "z.txt"))
    assert chunk_document("", "empty.txt") == []


def test_tokenizer_keeps_codes_whole_and_split():
    toks = tokenize("Spark_System_ABFS_OperationFailed")
    assert "spark_system_abfs_operationfailed" in toks
    assert {"abfs", "operation", "failed"} <= set(toks)


def test_bm25_ranks_rare_exact_term_first():
    docs = ["the job failed again", "ADLSGen2ForbiddenError means blocked", "job job job"]
    assert BM25(docs).search("ADLSGen2ForbiddenError job", 3)[0][0] == 1
    assert BM25([]).search("x", 3) == []


def test_rrf_rewards_agreement():
    assert rrf([["a", "b"], ["c", "b"]])[0][0] == "b"


def test_reingest_replaces_and_delete_removes(client, embedder):
    ix = HybridIndex(client, "docs", embedder)
    ix.add(chunk_document("## One\n\nalpha\n\n" + "## Two\n\n" + "beta " * 200, "d.md"))
    ix.add(chunk_document("## One\n\ngamma", "d.md"))
    assert ix.coll.count() == 1
    assert ix.search("gamma")[0].body == "gamma"
    ix.delete_sources({"d.md"})
    assert ix.search("gamma") == []


def test_mixing_embedders_is_refused(client, embedder):
    HybridIndex(client, "docs", embedder)
    other = type("Other", (type(embedder),), {"name": "test:other"})()
    with pytest.raises(RuntimeError, match="built with test:hash"):
        HybridIndex(client, "docs", other)


def test_reranker_reorders(client, embedder):
    class Longest:
        name = "longest"
        def scores(self, query, texts):
            return [len(t) for t in texts]
    ix = HybridIndex(client, "docs", embedder, Longest())
    ix.add(chunk_document("job", "short.md") + chunk_document("job " + "pad " * 50, "long.md"))
    assert ix.search("job")[0].source == "long.md"
    assert ix.search("job", rerank=False)[0].source == "short.md"


def test_uploads_survive_a_restart(tmp_path, embedder):
    ix = HybridIndex(persistent_client(tmp_path), "docs", embedder)
    ix.add(chunk_document("remember me", "a.md"))
    code = ("import sys; from altbrain.corpus import persistent_client as p; "
            "print(p(sys.argv[1]).get_collection('docs', embedding_function=None).count())")
    import subprocess, sys
    from pathlib import Path
    out = subprocess.run([sys.executable, "-c", code, str(tmp_path)], capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parent.parent)
    assert out.stdout.strip() == "1", out.stderr
