from langchain_community.vectorstores import FAISS

def create_vector_store(chunks, embedding_model):
    """
    Creates a FAISS vector store from document chunks.
    """
    vector_store = FAISS.from_documents(chunks, embedding_model)
    return vector_store

def save_vector_store(vector_store, path="data/faiss_index"):
    """
    Saves the FAISS index to disk.
    """
    vector_store.save_local(path)

def load_vector_store(path, embedding_model):
    """
    Loads a FAISS index from disk.
    """
    return FAISS.load_local(path, embedding_model, allow_dangerous_deserialization=True)
