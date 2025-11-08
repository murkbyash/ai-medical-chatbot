# src/vector_store.py

import os
# --- CHANGE HERE ---
from langchain_community.embeddings import HuggingFaceEmbeddings
# --- END CHANGE ---
from langchain_community.vectorstores import FAISS

# Import configuration
from src.config import INDEX_PATH

def load_faiss_index():
    """
    Loads the saved FAISS index from the local disk.
    """
    if not os.path.exists(INDEX_PATH):
        raise FileNotFoundError(
            f"FAISS index not found at {INDEX_PATH}. "
            "Please run 'python -m src.data_ingestion' first."
        )
    
    print("Loading FAISS index...")
    # --- CHANGE HERE ---
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'} # Or 'cuda' if you have a GPU
    )
    # --- END CHANGE ---
    
    try:
        return FAISS.load_local(
            INDEX_PATH, 
            embeddings,
            allow_dangerous_deserialization=True # Required for FAISS
        )
    except Exception as e:
        print(f"Error loading FAISS index: {e}")
        return None