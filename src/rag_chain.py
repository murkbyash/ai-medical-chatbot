# src/rag_chain.py

from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_classic.memory import ConversationBufferMemory
from langchain_classic.chains import ConversationalRetrievalChain
from src.config import (
    CUSTOM_PROMPT_TEMPLATE,
    RETRIEVER_SEARCH_KWARGS
)

def create_conversation_chain(vectorstore):
    print("Creating conversation chain...")
    
    llm = ChatOllama(
        model="tinyllama", # Or "phi3:mini" or "llama3" if your PC can run it
        temperature=0.7
    )
    
    memory = ConversationBufferMemory(
        memory_key="chat_history", 
        return_messages=True,
        
        # --- THIS IS THE FIX ---
        # Tell the memory that the 'answer' key is the real output
        output_key="answer"  
        # --- END OF FIX ---
    )
    
    prompt = PromptTemplate(
        template=CUSTOM_PROMPT_TEMPLATE, 
        input_variables=["context", "chat_history", "question"]
    )
    
    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(
            search_kwargs=RETRIEVER_SEARCH_KWARGS
        ),
        memory=memory,
        combine_docs_chain_kwargs={"prompt": prompt},
        return_source_documents=True
    )
    
    print("Conversation chain created successfully.")
    return chain