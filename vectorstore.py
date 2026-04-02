import faiss
import numpy as np
from rank_bm25 import BM25Okapi

class VectorStore:
    def __init__(self, dim):
        self.index = faiss.IndexFlatL2(dim)
        self.texts = []
        self.tokenized = []
        self.bm25 = None

    def add(self, embeddings, texts):
        if len(embeddings) != len(texts):
            raise ValueError("Embeddings and texts must have the same length.")

        if not embeddings:
            return

        self.index.add(np.array(embeddings, dtype="float32"))
        self.texts.extend(texts)

        self.tokenized = [text.split() for text in self.texts]
        self.bm25 = BM25Okapi(self.tokenized)

    def hybrid_search(self, query_embedding, query, k=10):
        if not self.texts:
            return []

        k = min(k, len(self.texts))
        D, I = self.index.search(
            np.array([query_embedding], dtype="float32"), k
        )

        semantic_results = [self.texts[i] for i in I[0] if i != -1]

        tokenized_query = query.split()
        keyword_scores = self.bm25.get_scores(tokenized_query)

        top_keyword_idx = np.argsort(keyword_scores)[-k:][::-1]
        keyword_results = [self.texts[i] for i in top_keyword_idx]

        merged_results = []
        seen = set()
        for text in semantic_results + keyword_results:
            if text not in seen:
                seen.add(text)
                merged_results.append(text)

        return merged_results
