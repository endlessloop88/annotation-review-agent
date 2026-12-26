from types import SimpleNamespace

from agent.embedding_retrieval import EmbeddingRetriever, FastEmbedEmbedder, HybridRetriever
from agent.retrieval import BM25Retriever

sections = [
    SimpleNamespace(title="Personal data", text="Replace any e-mail address or phone number with [redacted]."),
    SimpleNamespace(title="Tone", text="Furious or rude wording must be flagged."),
    SimpleNamespace(title="Labels", text="Pick exactly one category per submission."),
]

lexical = BM25Retriever(sections)
semantic = EmbeddingRetriever(sections, FastEmbedEmbedder())
hybrid = HybridRetriever(lexical, semantic)

for query in ["contact details", "the customer is yelling at us", "which class should I choose"]:
    print(query)
    for name, retriever in [("BM25      ", lexical), ("Embeddings", semantic), ("Hybrid    ", hybrid)]:
        results = retriever.search(query, k=2)
        print("  ", name, [(s.title, round(score, 3)) for s, score in results])