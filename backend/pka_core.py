"""Personal document collections: metadata in SQLite, chunks and vectors in Chroma."""
import os
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

from altbrain.chunking import chunk_document
from altbrain.corpus import DOCS_COLLECTION, persistent_client
from altbrain.embeddings import make_embedder
from altbrain.extract import extract_text
from altbrain.index import HybridIndex, rrf
from altbrain.rerank import make_reranker

DEFAULTS = [
    ("professional", "Software engineering, projects, work experience"),
    ("academic", "Education, research, coursework"),
    ("complete", "Complete profile - all information"),
    ("mba", "MBA applications, essays, leadership"),
]


class UnknownCollection(LookupError):
    pass


class MultiCollectionPKA:
    def __init__(self, api_key: str, db_path: str = "pka.db", client=None, embedder=None, reranker=None):
        self.db_path = db_path
        self.chroma_client = client or persistent_client()
        self.embedder = embedder or make_embedder(api_key=api_key)
        if self.embedder.name.startswith("lsa"):
            raise ValueError("the lsa embedder needs a fixed corpus; use openai or local for uploads")
        self.reranker = reranker or make_reranker()
        self.mode = os.getenv("RETRIEVAL_MODE", "hybrid")
        self._indexes: dict[str, HybridIndex] = {}
        with closing(self._db()) as conn, conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS collections (
                id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE NOT NULL,
                description TEXT, created_at TEXT NOT NULL)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT, collection_id INTEGER NOT NULL,
                filename TEXT NOT NULL, filepath TEXT NOT NULL, chunk_count INTEGER NOT NULL,
                uploaded_at TEXT NOT NULL, FOREIGN KEY (collection_id) REFERENCES collections (id))""")
        if not self._names():
            for name, description in DEFAULTS:
                self.create_collection(name, description)
        for name in self._names():   # a changed embedder fails here, not on the first question
            self._index(name)

    def _db(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _names(self) -> list[str]:
        with closing(self._db()) as conn:
            return [r[0] for r in conn.execute("SELECT name FROM collections ORDER BY id")]

    def _index(self, name: str) -> HybridIndex:
        if name not in self._indexes:
            self._indexes[name] = HybridIndex(self.chroma_client, name, self.embedder, self.reranker)
        return self._indexes[name]

    def _require(self, name: str) -> None:
        if name not in self._names():
            raise UnknownCollection(name)

    def create_collection(self, name: str, description: str) -> None:
        if name == DOCS_COLLECTION:
            raise ValueError(f"'{name}' is reserved for the on-call docs")
        self._index(name)
        with closing(self._db()) as conn, conn:
            conn.execute("INSERT OR IGNORE INTO collections (name, description, created_at) VALUES (?, ?, ?)",
                         (name, description, datetime.now().isoformat()))

    def list_collections(self) -> list[dict]:
        with closing(self._db()) as conn:
            rows = conn.execute("""SELECT c.name, c.description, c.created_at, COUNT(d.id)
                FROM collections c LEFT JOIN documents d ON d.collection_id = c.id
                GROUP BY c.id ORDER BY c.id""").fetchall()
        return [dict(zip(("name", "description", "created_at", "document_count"), r)) for r in rows]

    def delete_collection(self, name: str) -> None:
        self._require(name)
        self._index(name)   # so the Chroma collection exists even if it was never opened
        self.chroma_client.delete_collection(name)
        self._indexes.pop(name, None)
        with closing(self._db()) as conn, conn:
            conn.execute("DELETE FROM documents WHERE collection_id = (SELECT id FROM collections WHERE name = ?)", (name,))
            conn.execute("DELETE FROM collections WHERE name = ?", (name,))

    def ingest_document(self, file_path: str, collection_name: str, source: str | None = None) -> dict:
        """Index one file. Uploading the same name again replaces the old version."""
        self._require(collection_name)
        source = source or Path(file_path).name
        chunks = chunk_document(extract_text(file_path), source)
        self._index(collection_name).add(chunks)
        with closing(self._db()) as conn, conn:
            coll_id = conn.execute("SELECT id FROM collections WHERE name = ?", (collection_name,)).fetchone()[0]
            conn.execute("DELETE FROM documents WHERE collection_id = ? AND filename = ?", (coll_id, source))
            conn.execute("INSERT INTO documents (collection_id, filename, filepath, chunk_count, uploaded_at) "
                         "VALUES (?, ?, '', ?, ?)", (coll_id, source, len(chunks), datetime.now().isoformat()))
        return {"chunks": len(chunks), "collection": collection_name}

    def list_documents(self, collection_name: str) -> list[dict]:
        self._require(collection_name)
        with closing(self._db()) as conn:
            rows = conn.execute("""SELECT d.filename, d.chunk_count, d.uploaded_at FROM documents d
                JOIN collections c ON d.collection_id = c.id WHERE c.name = ? ORDER BY d.id""",
                                (collection_name,)).fetchall()
        return [dict(zip(("filename", "chunks", "uploaded_at"), r)) for r in rows]

    def delete_document(self, collection_name: str, filename: str) -> bool:
        self._require(collection_name)
        self._index(collection_name).delete_sources({filename})
        with closing(self._db()) as conn, conn:
            return conn.execute("DELETE FROM documents WHERE filename = ? AND collection_id = "
                                "(SELECT id FROM collections WHERE name = ?)", (filename, collection_name)).rowcount > 0

    def search_multi_collection(self, query: str, collections: list[str], n_results: int = 5) -> list[dict]:
        """Search each collection, then merge. Scores from separate BM25 indexes are
        not comparable, so without a reranker the merge uses ranks, like the fusion step."""
        known, found, rankings = set(self._names()), {}, []
        for name in dict.fromkeys(collections):
            if name not in known:
                continue
            hits = self._index(name).search(query, k=n_results, mode=self.mode)
            rankings.append([(name, h.id) for h in hits])
            found.update({(name, h.id): h for h in hits})
        if self.reranker:
            order = sorted(found, key=lambda key: -found[key].score)
        else:
            order = [key for key, _ in rrf(rankings)]
        return [{
            "content": found[key].body,
            "source": found[key].source + (f" > {found[key].heading}" if found[key].heading else ""),
            "collection": key[0],
            "score": found[key].score,
        } for key in order[:n_results]]
