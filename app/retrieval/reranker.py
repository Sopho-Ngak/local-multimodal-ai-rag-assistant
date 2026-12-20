from functools import lru_cache
from sentence_transformers import CrossEncoder


@lru_cache(maxsize=1)
def _load_reranker() -> CrossEncoder:
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def rerank(query: str, candidates: list[dict], top_k: int = 5) -> list[dict]:
    """Re-scores RRF candidates with a Cross-Encoder and returns the top_k best chunks."""
    if not candidates:
        return []

    model = _load_reranker()
    pairs = [(query, c["content"]) for c in candidates]
    scores = model.predict(pairs)

    for chunk, score in zip(candidates, scores):
        chunk["rerank_score"] = round(float(score), 4)

    ranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
    return ranked[:top_k]