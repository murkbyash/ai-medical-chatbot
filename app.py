# app.py

import os
import streamlit as st
from dotenv import load_dotenv

# Import your modular functions
from src.vector_store import load_faiss_index
from src.rag_chain import create_conversation_chain
from src.config import PDF_PATH

# --- Page Configuration ---
st.set_page_config(
    page_title="AI Medical Assistant",
    page_icon="🩺",
    layout="wide"  # Uses the full screen width
)
st.title("🩺 AI Medical Assistant")

# --- Load Environment Variables ---
load_dotenv()

# --- Helper Functions (with Streamlit Caching) ---
@st.cache_resource
def get_vectorstore():
    """Loads the FAISS index (cached)."""
    if not os.path.exists(PDF_PATH):
        st.error(f"PDF file not found at {PDF_PATH}. Please add it to the 'data' folder.")
        return None
        
    try:
        return load_faiss_index()
    except FileNotFoundError as e:
        st.error(str(e))
        st.info("Please run the ingestion script first.")
        st.code("python -m src.data_ingestion")
        return None

@st.cache_resource
def get_conversation_chain(_vectorstore):
    """Creates the RAG chain (cached)."""
    if _vectorstore:
        return create_conversation_chain(_vectorstore)
    return None

# --- Main Application Logic ---
vectorstore = get_vectorstore()

if vectorstore:
    # Initialize chain and history
    if "conversation" not in st.session_state:
        st.session_state.conversation = get_conversation_chain(vectorstore)
    
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    st.write("Ask me any questions about the medical information in your document.")

    # --- Chat Interface ---
    
    # Display past messages
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Get user input
    user_question = st.chat_input("What is your medical question?")

    if user_question:
        # Add user message to UI
        st.session_state.chat_history.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        # Get bot response
        if st.session_state.conversation:
            with st.spinner("Thinking..."):
                
                # Use .invoke() which is the modern way to call the chain
                response = st.session_state.conversation.invoke({"question": user_question})
                bot_answer = response["answer"]
                
                # Get the source documents from the response
                source_docs = response.get("source_documents")
                
                # Add bot message to UI
                st.session_state.chat_history.append({"role": "assistant", "content": bot_answer})
                with st.chat_message("assistant"):
                    st.markdown(bot_answer)
                    
                    # Add an expander to show the source documents
                    if source_docs:
                        with st.expander("Show Sources"):
                            for i, doc in enumerate(source_docs):
                                # Try to get page number, default to 'N/A' if not available
                                page_num = doc.metadata.get('page', 'N/A')
                                if page_num != 'N/A':
                                    page_num += 1 # Add 1 because page numbers are often 0-indexed
                                    
                                st.write(f"**Source {i+1} (from page {page_num}):**")
                                st.info(doc.page_content)
        else:
            st.error("Conversation chain is not initialized.")
else:
    st.warning("The knowledge base (FAISS index) is not loaded or the PDF file is missing.")