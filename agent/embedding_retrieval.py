"""Embedding-based retrieval and hybrid (BM25 + vectors) search over guideline sections.

Same interface as BM25Retriever: search(query, k) -> [(section, score), ...].
The embedding model is optional and imported lazily, so the rest of the project and the
tests work without it. Any object with embed(texts) -> list[list[float]] can be used.
"""
import math

from .guidelines import Section

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


class FastEmbedEmbedder:
    """Local embedding model, no API key needed. Requires `pip install fastembed`."""

    def __init__(self, model_name: str = DEFAULT_MODEL):
        from fastembed import TextEmbedding  # lazy import, like the Anthropic SDK

        self.model = TextEmbedding(model_name=model_name)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self.model.embed(texts)]


def _normalize(vector: list[float]) -> list[float]:
    length = math.sqrt(sum(x * x for x in vector))
    return [x / length for x in vector] if length else list(vector)


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class EmbeddingRetriever:
    def __init__(self, sections: list[Section], embedder, min_score: float = 0.0):
        self.sections = sections
        self.embedder = embedder
        self.min_score = min_score
        texts = [f"{s.title}. {s.text}" for s in sections]
        self.vectors = [_normalize(v) for v in embedder.embed(texts)] if sections else []

    def search(self, query: str, k: int = 3) -> list[tuple[Section, float]]:
        if not self.sections:
            return []
        query_vector = _normalize(self.embedder.embed([query])[0])
        scored = [(section, _dot(query_vector, vector)) for section, vector in zip(self.sections, self.vectors)]
        scored = [pair for pair in scored if pair[1] > self.min_score]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:k]


class HybridRetriever:
    """Combines two retrievers with Reciprocal Rank Fusion: score = sum(1 / (rrf_k + rank))."""

    def __init__(self, lexical, semantic, rrf_k: int = 60, candidates: int = 10):
        self.lexical = lexical
        self.semantic = semantic
        self.rrf_k = rrf_k
        self.candidates = candidates

    def search(self, query: str, k: int = 3) -> list[tuple[Section, float]]:
        fused: dict[int, list] = {}
        for retriever in (self.lexical, self.semantic):
            for rank, (section, _score) in enumerate(retriever.search(query, self.candidates), start=1):
                entry = fused.setdefault(id(section), [section, 0.0])
                entry[1] += 1.0 / (self.rrf_k + rank)
        ranked = sorted(fused.values(), key=lambda item: item[1], reverse=True)
        return [(section, score) for section, score in ranked[:k]]


def build_hybrid_retriever(sections: list[Section], embedder=None) -> HybridRetriever:
    from .retrieval import BM25Retriever

    embedder = embedder or FastEmbedEmbedder()
    return HybridRetriever(BM25Retriever(sections), EmbeddingRetriever(sections, embedder))