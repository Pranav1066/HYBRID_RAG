from embedder import get_embeddings

def retrieve(query, vectorstore, k=10):
    query_embedding = get_embeddings([query])[0]
    results = vectorstore.hybrid_search(query_embedding,query, k)
    return results 