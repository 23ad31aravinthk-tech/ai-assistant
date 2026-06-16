#  AI Research Assistant

A powerful, complete web application built with **Python, Streamlit, LangChain, FAISS, and Google Gemini**. This tool allows researchers to upload PDFs, extract knowledge, and interact with documents using Retrieval-Augmented Generation (RAG).

## ✨ Features

- **📄 Multi-PDF Support**: Upload and process multiple research papers simultaneously.
- **💬 AI Chat Interface**: Ask complex questions and get answers based on your documents.
- **🔍 Smart Retrieval**: Uses FAISS & Sentence Transformers for semantic search.
- **📖 Source Citation**: Automatically cites the source file and page for every answer.
- **📝 Summary Generation**: Get a high-level overview of your documents in one click.
- **📓 Study Notes**: Automatically convert research into structured markdown notes.
- **❓ MCQ Generation**: Generate quiz questions to test your understanding.
- **📚 History Management**: Keeps track of your conversation within the session.

---

## 🛠️ Architecture

1.  **PDF Loader**: Extracts text and metadata using `PyPDFLoader`.
2.  **Text Splitter**: Uses `RecursiveCharacterTextSplitter` to create meaningful context chunks.
3.  **Embeddings**: Local `SentenceTransformer` (`all-MiniLM-L6-v2`) converts text to vectors.
4.  **Vector Store**: `FAISS` stores and indexes vectors for fast similarity search.
5.  **Retrieval**: Finds the top-K most relevant chunks for any user query.
6.  **LLM (Gemini)**: Google Gemini 1.5 Flash synthesizes the final answer using the retrieved context.

---

## 🚀 Setup & Installation

### 1. Prerequisite
- **Python 3.11+** installed.
- **Google Gemini API Key** (Get it from [Google AI Studio](https://aistudio.google.com/)).

### 2. Clone and Install Dependencies
```bash
# Navigate to the project directory
cd AI_Research_Assistant

# Install requirements
pip install -r requirements.txt
```

### 3. Run the Application
```bash
streamlit run app.py
```

---

## 📖 How to Use

1.  **Enter API Key**: Paste your Google Gemini API Key in the sidebar.
2.  **Upload PDFs**: Drag and drop your research papers into the sidebar uploader.
3.  **Process**: Click "Process Documents" to build the vector index.
4.  **Interact**:
    - Type questions in the chat box at the bottom.
    - Use the sidebar buttons to generate **Summaries**, **Notes**, or **MCQs**.
5.  **Citations**: Check the expandable section under AI responses to see the exact text chunks used.

---

## 🧪 Dependencies
- `streamlit` - Frontend UI
- `langchain` - RAG Orchestration
- `google-generativeai` - Gemini Integration
- `faiss-cpu` - Vector Database
- `sentence-transformers` - Local Embeddings
- `pypdf` - PDF Text Extraction

---

###  Screenshots
## Project Screenshot

![Project Screenshot](screenshots/project_image.png)

---




