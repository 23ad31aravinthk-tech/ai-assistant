import streamlit as st
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
from utils.pdf_loader import load_pdfs
from utils.chunking import split_documents
from utils.embedding import get_embedding_model
from utils.vector_store import create_vector_store, save_vector_store, load_vector_store
from utils.retrieval import get_relevant_chunks
from utils.llm import get_gemini_llm, generate_answer, generate_summary, generate_notes, generate_mcqs

# --- Page Config ---
st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS for Premium Look ---
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .main {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    
    .stButton>button {
        width: 100%;
        border-radius: 10px;
        height: 3em;
        background-color: #4F46E5;
        color: white;
        font-weight: 600;
        border: none;
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        background-color: #4338CA;
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(79, 70, 229, 0.3);
    }
    
    .stTextInput>div>div>input {
        border-radius: 10px;
    }
    
    .chat-message {
        padding: 1.5rem; border-radius: 0.5rem; margin-bottom: 1rem; display: flex
    }
    .chat-message.user {
        background-color: #E0E7FF;
        border-left: 5px solid #4F46E5;
    }
    .chat-message.bot {
        background-color: #FFFFFF;
        border-left: 5px solid #10B981;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    .chat-message .avatar {
      width: 15%;
    }
    .chat-message .avatar img {
      max-width: 50px;
      max-height: 50px;
      border-radius: 50%;
      object-fit: cover;
    }
    .chat-message .content {
      width: 85%;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E5E7EB;
    }
    
    .sidebar-header {
        font-size: 1.5rem;
        font-weight: 700;
        color: #1F2937;
        margin-bottom: 1rem;
    }
    </style>
    """, unsafe_allow_html=True)

# --- Session State Initialization ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "processing_done" not in st.session_state:
    st.session_state.processing_done = False

# --- App Header ---
st.title("AI Research Assistant")
st.write("Upload your research papers and chat with them using Google Gemini & FAISS RAG.")

# --- Sidebar ---
with st.sidebar:
    st.markdown("<div class='sidebar-header'>Configuration</div>", unsafe_allow_html=True)
    
    google_api_key = st.text_input(
        "Google API Key",
        value=os.environ.get("GOOGLE_API_KEY", ""),
        type="password",
        help="Enter your Gemini API key"
    )
    if google_api_key:
        os.environ["GOOGLE_API_KEY"] = google_api_key
    
    st.divider()
    
    uploaded_files = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)
    
    if st.button("Process Documents"):
        if not google_api_key:
            st.error("Please provide a Google API Key.")
        elif not uploaded_files:
            st.warning("Please upload at least one PDF.")
        else:
            with st.spinner("Processing Documents..."):
                try:
                    # 1. Load PDFs
                    docs = load_pdfs(uploaded_files)
                    # 2. Chunk Documents
                    chunks = split_documents(docs)
                    # 3. Create Vector Store
                    embed_model = get_embedding_model()
                    vector_store = create_vector_store(chunks, embed_model)
                    st.session_state.vector_store = vector_store
                    st.session_state.processing_done = True
                    st.success(f"Processed {len(uploaded_files)} files into {len(chunks)} chunks.")
                except Exception as e:
                    st.error(f"Error processing files: {str(e)}")

    st.divider()
    
    if st.session_state.processing_done:
        st.markdown("### Research Tools")
        if st.button("Generate Summary"):
            st.session_state.tool_action = "summary"
        if st.button("Create Study Notes"):
            st.session_state.tool_action = "notes"
        if st.button("Generate MCQs"):
            st.session_state.tool_action = "mcqs"
            
    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

# --- Main Interface ---

# Display chat messages from history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Handle Research Tools Actions
if "tool_action" in st.session_state and st.session_state.vector_store:
    action = st.session_state.tool_action
    del st.session_state.tool_action # Reset
    
    with st.spinner(f"Performing {action}..."):
        try:
            llm = get_gemini_llm()
            # Get samples from vector store for context
            # (In a real app, you might want to summarize in chunks if the doc is huge)
            all_content = " ".join([doc.page_content[:2000] for doc in st.session_state.vector_store.similarity_search("", k=3)])
            
            if action == "summary":
                response = generate_summary(llm, all_content)
                st.session_state.messages.append({"role": "assistant", "content": f"###  Document Summary\n{response}"})
            elif action == "notes":
                response = generate_notes(llm, all_content)
                st.session_state.messages.append({"role": "assistant", "content": f"###  Study Notes\n{response}"})
            elif action == "mcqs":
                response = generate_mcqs(llm, all_content)
                st.session_state.messages.append({"role": "assistant", "content": f"###  Quiz Questions\n{response}"})
            
            st.rerun()
        except Exception as e:
            st.error(f"Action failed: {str(e)}")

# Chat Input
if prompt := st.chat_input("Ask a question about your research..."):
    if not st.session_state.vector_store:
        st.warning("Please process your documents first.")
    else:
        # Display user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    # Retrieve relevant chunks
                    relevant_docs = get_relevant_chunks(st.session_state.vector_store, prompt)
                    context = "\n\n".join([f"[Source: {d.metadata.get('source', 'Unknown')}, Page: {d.metadata.get('page', '?')}]\n{d.page_content}" for d in relevant_docs])
                    
                    llm = get_gemini_llm()
                    response = generate_answer(llm, context, prompt)
                    
                    st.markdown(response)
                    
                    # Optional: Display Citations Expander
                    with st.expander("View Source Citations"):
                        for i, doc in enumerate(relevant_docs):
                            st.write(f"**Chunk {i+1}** (from {doc.metadata.get('source', 'PDF')}):")
                            st.info(doc.page_content[:300] + "...")
                    
                    st.session_state.messages.append({"role": "assistant", "content": response})
                except Exception as e:
                    st.error(f"Error generating response: {str(e)}")
