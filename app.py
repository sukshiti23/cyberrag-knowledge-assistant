# STEP 3
"""
- Set up the environment variable
- Load vector stores, prompt templates and llms
- Setting up the frontend
""" 

# Importing the dependencies
import os
import streamlit as st
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

load_dotenv()

# Setting up environment variable
HF_TOKEN = os.getenv("HF_TOKEN")

DB_FAISS_PATH = "vectorstore/db_faiss"

# Setting up cache
@st.cache_resource

# Setting up the vector store
def get_vectorstore():
    embedding_model = HuggingFaceEmbeddings(
        model_name = "sentence-transformers/all-MiniLM-L6-v2"
    )
    db = FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)
    return db

# Set up the llm
def load_llm(hf_repo_id, hf_token):
    llm = HuggingFaceEndpoint(
        repo_id = hf_repo_id,
        huggingfacehub_api_token=hf_token,
        max_new_tokens=1536,
        temperature=0,
        task="conversational"
    )
    chat_model = ChatHuggingFace(
        llm=llm
    )
    return chat_model
# System prompt
SYSTEM_PROMPT = """
You are CyberRAG, a cybersecurity question-answering assistant.

Answer the user's question using the provided context.

Rules:
1. Use only information contained in the context.
2. If the context contains information that is relevant to the question, answer using that information.
3. Do not say that you don't know if the context provides relevant information.
4. If the context is completely unrelated to the question, respond exactly:
"Hey! I don't seem to know this information. Sorry!"
5. Do not use outside knowledge.
6. Give a clear and concise answer.

Context:
{context}

Question:
{input}

Answer:
"""
# Q&A chain
def build_qa_chain(HF_REPO_ID, HF_TOKEN):
    llm = load_llm(HF_REPO_ID, HF_TOKEN)
    vectorstore = get_vectorstore()

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{input}")
    ])

    combine_docs_chain = create_stuff_documents_chain(llm, prompt)
    retriever = vectorstore.as_retriever(search_kwargs={'k':6})
    qa_chain = create_retrieval_chain(retriever, combine_docs_chain)
    return qa_chain

# Main function to integrate the backend with streamlit frontend
def main():
    st.markdown(
    """
    <h1 style='text-align: center; margin-bottom: 0;'>
        CyberRAG
    </h1>

    <h3 style='text-align: center; font-size: 18px; color: gray; margin-top: 5px;'>
        Your Knowledge Base for Smarter Cybersecurity
    </h3>
    """,
    unsafe_allow_html=True
)

    if 'messages' not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        st.chat_message(message['role']).markdown(message['content'])

    prompt = st.chat_input("Please enter your query...")

    if prompt:
        st.chat_message('user').markdown(prompt)
        st.session_state.messages.append({'role':'user', 'content':prompt})


        HF_REPO_ID = "deepseek-ai/DeepSeek-V4-Flash-0731"

        try:

            qa_chain = build_qa_chain(HF_REPO_ID, HF_TOKEN)

            response = qa_chain.invoke({'input':prompt})
            #st.write(response) 
            res = response['answer']
            sources = response['context']

            empty_fallback = "I got an empty response from model."
            if not res or not res.strip():
                res = empty_fallback

            NO_ANSWER_MSG = "Hey! I don't seem to know this information. Sorry!"

            st.chat_message('assistant').markdown(res)

            # Only show sources if the model actually found relevant context
            if res.strip() != NO_ANSWER_MSG:
                for i, doc in enumerate(sources, 1):
                    source_file = doc.metadata.get('source', 'Unknown file')
                    page = doc.metadata.get('page', 'Unknown page')
                    st.markdown(f"**[{i}]** {source_file} — page {page}")

            st.session_state.messages.append({'role':'assistant','content':res, 'sources':sources})
        except Exception as e:
            st.error(f"Error: {str(e)}")

if __name__ == "__main__":
    main()