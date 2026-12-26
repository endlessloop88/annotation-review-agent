from types import SimpleNamespace

from agent.embedding_retrieval import EmbeddingRetriever, HybridRetriever
from agent.retrieval import BM25Retriever, tokenize

# Words that mean the same thing share one dimension, like a real embedding model would.
CONCEPTS = {
    "email": 0, "mail": 0, "phone": 0, "contact": 0, "address": 0,
    "furious": 1, "rude": 1, "angry": 1, "insult": 1,
    "category": 2, "label": 2, "class": 2,
}


class FakeEmbedder:
    def embed(self, texts):
        vectors = []
        for text in texts:
            vector = [0.0, 0.0, 0.0]
            for token in tokenize(text):
                if token in CONCEPTS:
                    vector[CONCEPTS[token]] += 1.0
            vectors.append(vector)
        return vectors


SECTIONS = [
    SimpleNamespace(title="Personal data", text="Replace any e-mail address or phone number with [redacted]."),
    SimpleNamespace(title="Tone", text="Furious or rude wording must be flagged."),
    SimpleNamespace(title="Labels", text="Pick exactly one category per submission."),
]


def test_embedding_finds_a_match_without_shared_words():
    lexical = BM25Retriever(SECTIONS)
    semantic = EmbeddingRetriever(SECTIONS, FakeEmbedder())
    assert lexical.search("contact details") == []  # no word in common, BM25 finds nothing
    assert semantic.search("contact details", k=1)[0][0].title == "Personal data"


def test_hybrid_keeps_exact_matches_and_adds_semantic_ones():
    hybrid = HybridRetriever(BM25Retriever(SECTIONS), EmbeddingRetriever(SECTIONS, FakeEmbedder()))
    assert hybrid.search("contact details", k=1)[0][0].title == "Personal data"
    assert hybrid.search("category", k=1)[0][0].title == "Labels"


def test_hybrid_returns_each_section_once_and_respects_k():
    hybrid = HybridRetriever(BM25Retriever(SECTIONS), EmbeddingRetriever(SECTIONS, FakeEmbedder()))
    results = hybrid.search("rude phone label", k=2)
    titles = [section.title for section, _ in results]
    assert len(titles) == len(set(titles)) <= 2


def test_empty_sections():
    assert EmbeddingRetriever([], FakeEmbedder()).search("anything") == []