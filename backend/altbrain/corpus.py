"""Load the bundled docs and build an index over them."""
from pathlib import Path

import chromadb
from chromadb.config import Settings

from . import BACKEND, DATA_DIR
from .chunking import chunk_document
from .index import HybridIndex

DOCS = BACKEND / "data" / "docs"
DOCS_COLLECTION = "fabric-docs"


def chunk_docs(text: str, source: str):
    return chunk_document(text, source, skip_boilerplate=True)


def persistent_client(path: str | Path | None = None):
    # v1 used Client(Settings(persist_directory=...)), which keeps data in memory
    # only on Chroma 1.x, so every upload was lost on restart.
    return chromadb.PersistentClient(str(path or DATA_DIR / "chroma_db"),
                                     settings=Settings(anonymized_telemetry=False))


def memory_client():
    return chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False, allow_reset=True))


def load_docs(root: Path = DOCS) -> list[tuple[str, str]]:
    return [(str(p.relative_to(root)), p.read_text(encoding="utf-8")) for p in sorted(root.rglob("*.md"))]


def build_docs_index(client, embedder, reranker=None, chunker=chunk_docs,
                     name: str = DOCS_COLLECTION) -> HybridIndex:
    index = HybridIndex(client, name, embedder, reranker)
    chunks = [c for source, text in load_docs() for c in chunker(text, source)]
    index.add(chunks)
    return index


def open_docs_index(client, embedder, reranker=None) -> HybridIndex:
    """Bring the stored index in line with the docs on disk, embedding only what changed.

    Covers the first run, a build that died halfway, edited docs and chunker changes.
    LSA keeps no state between runs, so it always rebuilds.
    """
    if embedder.name.startswith("lsa"):
        return build_docs_index(client, embedder, reranker)
    index = HybridIndex(client, DOCS_COLLECTION, embedder, reranker)
    wanted = {source: chunk_docs(text, source) for source, text in load_docs()}
    stored = index.bodies()
    index.delete_sources(set(stored) - set(wanted))
    index.add([c for source, chunks in wanted.items()
               if stored.get(source, {}) != {c.id: c.body for c in chunks} for c in chunks])
    return index
