"""Second-stage ranking. The first stage scores query and chunk separately; a
cross-encoder reads them together, which is slower and more accurate, so it only
sees the short candidate list."""
import os


class CrossEncoderReranker:
    def __init__(self, model: str | None = None):
        from sentence_transformers import CrossEncoder
        self.name = model or os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
        self.model = CrossEncoder(self.name)

    def scores(self, query: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self.model.predict([(query, t) for t in texts])]


def make_reranker(kind: str | None = None):
    kind = kind or os.getenv("RERANKER", "none")
    if kind == "none":
        return None
    if kind == "cross-encoder":
        return CrossEncoderReranker()
    raise ValueError(f"unknown reranker: {kind}")
