# src/config.py

# --- File Paths ---
# Path to the medical PDF file
PDF_PATH = "data/Medical_book.pdf" 
# (IMPORTANT: Change "your-medical-book.pdf" to your PDF's actual filename)

# Path to the directory where the FAISS index will be saved
INDEX_PATH = "faiss_index_store"


# --- RAG Chain Settings ---
# Number of relevant documents to retrieve
RETRIEVER_SEARCH_KWARGS = {"k": 6}

# LLM model settings
RAG_CHAIN_MODEL_NAME = "gpt-3.5-turbo"
RAG_CHAIN_TEMPERATURE = 0.7

# --- Custom Prompt Template ---
# CUSTOM_PROMPT_TEMPLATE = """
# You are an AI medical assistant. Use the following pieces of context to answer the user's question.
# If you don't know the answer, just say that you don't know, don't try to make up an answer.
# Always provide helpful and safe medical information.

# Context: {context}
# Chat History: {chat_history}
# Question: {question}

# Helpful Answer:
# """

# src/config.py

# ... (keep your other settings) ...

# --- Custom Prompt Template v2 ---
CUSTOM_PROMPT_TEMPLATE = """
You are an expert AI medical assistant. Your task is to answer the user's question based *only* on the following pieces of context.

Here is the context you've been given:
<context>
{context}
</context>

Here is the chat history:
<chat_history>
{chat_history}
</chat_history>

User's Question:
<question>
{question}
</question>

Please follow these instructions *exactly*:
1.  **Synthesize** the information from the context. Do not just list the facts.
2.  **Structure** your answer in a logical, easy-to-read way. Use bullet points or paragraphs if it helps.
3.  **Be comprehensive:** Try to answer all parts of the user's question using the context.
4.  **Be safe:** If the user asks for medical advice, provide the factual information from the context but *always* include a disclaimer to consult a medical professional.
5.  **Stick to the context:** If the context does not contain the answer, state that you cannot find that information in the provided documents. Do not use any outside knowledge.

Helpful Answer:
"""