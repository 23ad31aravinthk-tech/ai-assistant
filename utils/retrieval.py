def get_relevant_chunks(vector_store, query, k=5):
    """
    Performs similarity search and retrieves top k chunks.
    """
    return vector_store.similarity_search(query, k=k)
