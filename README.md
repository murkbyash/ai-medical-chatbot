# 🩺 AI-Powered Medical Chatbot (100% Open Source)

> A modular, Retrieval-Augmented Generation (RAG) chatbot built with Streamlit, FAISS, and Ollama. This app lets you "chat" with your medical documents locally, for free, and with complete privacy.

This project takes a complex PDF document, processes it, and allows you-to ask questions in natural language. It is built to be 100% open-source, running on your local machine without any API keys.

## ✨ Key Features

* **Chat with Your Data:** Ask complex questions about your PDF documents.
* **100% Local & Private:** Uses **Ollama** for the LLM and **FAISS** for the vector store. No data ever leaves your computer.
* **Show Your Sources:** Every answer includes the exact text chunks from the document that were used to generate the response, building trust and allowing for fact-checking.
* **Modular Code:** The project is built with a clean `src` directory, separating the UI (`app.py`), RAG chain (`rag_chain.py`), and data processing (`data_ingestion.py`).
* **Custom UI:** A clean Streamlit interface with a dark theme.

## 🛠️ Tech Stack

* **Framework:** Streamlit
* **LLM:** Ollama (running models like `llama3`, `phi3:mini`, or `tinyllama`)
* **Vector Store:** FAISS (for high-speed local similarity search)
* **Core AI Library:** LangChain
* **PDF Processing:** `pypdf`, `langchain-text-splitters`
* **Embeddings:** `langchain-huggingface` (using `all-MiniLM-L6-v2`)

---

## 🚀 How to Run Locally

Follow these steps to set up and run the project on your own machine.

### Prerequisites

1.  **Python 3.10+**
2.  **Ollama:** You *must* have the [Ollama desktop app](https://ollama.com/) installed and running.

### 1. Clone the Repository

```bash
git clone [https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git](https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git)
cd YOUR_REPO_NAME
