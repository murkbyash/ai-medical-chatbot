# src/data_ingestion.py

import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
# --- CHANGE HERE ---
from langchain_community.embeddings import HuggingFaceEmbeddings
# --- END CHANGE ---
from langchain_community.vectorstores import FAISS

# Import configuration
from src.config import PDF_PATH, INDEX_PATH

def create_index():
    """
    Reads a PDF, splits it into chunks, creates embeddings,
    and saves them to a local FAISS index.
    """
    # Load API key (still good practice, but not needed for embeddings)
    load_dotenv()
    
    if not os.path.exists(PDF_PATH):
        print(f"Error: PDF file not found at {PDF_PATH}")
        return

    try:
        # 1. Load the PDF
        print(f"Loading documents from {PDF_PATH}...")
        loader = PyPDFLoader(PDF_PATH)
        documents = loader.load()

        if not documents:
            print("Error: No documents were loaded from the PDF.")
            return

        # 2. Split documents into chunks
        print("Splitting documents into chunks...")
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        texts = text_splitter.split_documents(documents)

        if not texts:
            print("Error: Could not split documents into text chunks.")
            return

        # 3. Create embeddings
        print("Creating embeddings (this may take a moment)...")
        # --- CHANGE HERE ---
        # Use a free, local embedding model
        embeddings = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'} # Or 'cuda' if you have a GPU
        )
        # --- END CHANGE ---

        # 4. Build and save FAISS Index
        print("Building and saving FAISS index...")
        vectorstore = FAISS.from_documents(texts, embeddings)
        vectorstore.save_local(INDEX_PATH)
        
        print(f"--- SUCCESS ---")
        print(f"FAISS index saved successfully to '{INDEX_PATH}'")

    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    create_index()