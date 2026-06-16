from langchain_community.embeddings import HuggingFaceEmbeddings

def get_embedding_model(model_name="all-MiniLM-L6-v2"):
    """
    Initializes and returns the SentenceTransformer embedding model.
    """
    return HuggingFaceEmbeddings(model_name=model_name)
