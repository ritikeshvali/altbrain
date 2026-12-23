"""One searchable collection: dense vectors in Chroma, BM25 in memory, fused with RRF."""
import threading
from dataclasses import dataclass, replace

from .bm25 import BM25
from .chunking import Chunk

RRF_K = 60
POOL = 30


@dataclass
class Hit:
    id: str
    source: str
    title: str
    heading: str
    body: str
    score: float
    collection: str = ""


def rrf(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Reciprocal rank fusion: score = sum of 1 / (k + rank).

    It uses ranks only, so cosine similarity and BM25 scores never have to be
    put on the same scale.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda s: (-s[1], s[0]))


class HybridIndex:
    def __init__(self, client, name: str, embedder, reranker=None):
        self.name, self.embedder, self.reranker = name, embedder, reranker
        self.coll = client.get_or_create_collection(
            name, embedding_function=None,
            metadata={"hnsw:space": "cosine", "embedder": embedder.name})
        # Vectors from two models are not comparable, and Chroma would not notice.
        stored = (self.coll.metadata or {}).get("embedder")
        if stored != embedder.name:
            raise RuntimeError(f"collection '{name}' was built with {stored}, not {embedder.name}. "
                               "Delete it and ingest again.")
        # (BM25, ids, hits) as one object, so a reader never sees half of an update.
        self._snapshot: tuple[BM25, list[str], dict[str, Hit]] | None = None
        self._lock = threading.RLock()

    # writes
    def add(self, chunks: list[Chunk]) -> int:
        """Replace every source present in `chunks` with its new chunks."""
        if not chunks:
            return 0
        # Embed first. If the API call fails, the old version is still there.
        vectors = self.embedder.embed_documents([c.text for c in chunks])
        new_ids = {c.id for c in chunks}
        with self._lock:
            old = self.coll.get(where={"source": {"$in": sorted({c.source for c in chunks})}}, include=[])["ids"]
            for i in range(0, len(chunks), 1000):
                batch = chunks[i:i + 1000]
                self.coll.upsert(
                    ids=[c.id for c in batch], embeddings=vectors[i:i + 1000].tolist(),
                    documents=[c.body for c in batch],
                    metadatas=[{"source": c.source, "title": c.title, "heading": c.heading,
                                "context": c.text[:len(c.text) - len(c.body)]} for c in batch])
            if stale := [i for i in old if i not in new_ids]:
                self.coll.delete(ids=stale)
            self._snapshot = None
        return len(chunks)

    def delete_sources(self, sources: set[str]) -> None:
        with self._lock:
            if sources and self.coll.count():
                self.coll.delete(where={"source": {"$in": sorted(sources)}})
            self._snapshot = None

    # reads
    def _load(self) -> tuple[BM25, list[str], dict[str, Hit]]:
        """Rebuild BM25 from Chroma after any write. Chroma stays the only source of truth."""
        with self._lock:
            if self._snapshot is None:
                data = self.coll.get(include=["documents", "metadatas"])
                rows = sorted(zip(data["ids"], data["documents"], data["metadatas"]), key=lambda r: r[0])
                hits = {i: Hit(i, m["source"], m["title"], m["heading"], d, 0.0, self.name) for i, d, m in rows}
                self._snapshot = (BM25([m["context"] + d for _, d, m in rows]), [r[0] for r in rows], hits)
            return self._snapshot

    def bodies(self) -> dict[str, dict[str, str]]:
        """{source: {chunk id: body}} for everything stored."""
        out: dict[str, dict[str, str]] = {}
        for h in self._load()[2].values():
            out.setdefault(h.source, {})[h.id] = h.body
        return out

    def dense(self, query: str, k: int) -> list[str]:
        n = min(k, self.coll.count())
        if not n:
            return []
        res = self.coll.query(query_embeddings=[self.embedder.embed_query(query).tolist()],
                              n_results=n, include=[])
        return res["ids"][0]

    def sparse(self, query: str, k: int) -> list[str]:
        bm25, ids, _ = self._load()
        return [ids[i] for i, _ in bm25.search(query, k)]

    def search(self, query: str, k: int = 5, mode: str = "hybrid", rerank: bool = True) -> list[Hit]:
        by_id = self._load()[2]
        if mode == "dense":
            ranked = rrf([self.dense(query, POOL)])
        elif mode == "sparse":
            ranked = rrf([self.sparse(query, POOL)])
        elif mode == "hybrid":
            ranked = rrf([self.dense(query, POOL), self.sparse(query, POOL)])
        else:
            raise ValueError(f"unknown mode: {mode}")
        hits = [replace(by_id[i], score=s) for i, s in ranked if i in by_id]
        if rerank and self.reranker and hits:
            pool = hits[:POOL]
            texts = [f"{h.title} > {h.heading}\n{h.body}" for h in pool]
            for h, s in zip(pool, self.reranker.scores(query, texts)):
                h.score = s
            hits = sorted(pool, key=lambda h: (-h.score, h.id))
        return hits[:k]
