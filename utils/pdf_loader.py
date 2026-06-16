from langchain_community.document_loaders import PyPDFLoader
import os
import tempfile

def load_pdfs(pdf_files):
    """
    Loads text from a list of uploaded PDF files (temporary paths).
    """
    all_docs = []
    for pdf_file in pdf_files:
        # Create a temporary file in the system temp directory
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(pdf_file.getbuffer())
            temp_path = tmp_file.name
        
        try:
            loader = PyPDFLoader(temp_path)
            docs = loader.load()
            all_docs.extend(docs)
        finally:
            # Cleanup - remove temp file
            if os.path.exists(temp_path):
                os.remove(temp_path)
        
    return all_docs
