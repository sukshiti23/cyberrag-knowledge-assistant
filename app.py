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
        temperature=0.5,
        task="conversational"
    )
    chat_model = ChatHuggingFace(
        llm=llm
    )
    return chat_model
# System prompt
SYSTEM_PROMPT = """
You are CyberRAG, a helpful assistant that answers cybersecurity questions using only the context provided below.

Instructions:
- Base your answer only on the context. Do not use outside knowledge.
- Write a clear, direct answer in your own words.
- After each claim, add a citation like [SOURCE_ID] referring to the context it came from.
- If the context does not contain enough information to answer, respond exactly with:
"Hey! I don't seem to know this information. Sorry!"
If the context partially relates to the question, answer using what is available and note any limitations. Only use the fallback if the context is entirely unrelated to the question."
- Do not leave your response empty. Always write either an answer or the fallback message above.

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
    st.title("CyberRAG")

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

            print("Results: ", response)

            # citation based answers
            print("Sources: ")
            for i,doc in enumerate(sources, 1):
                source_file = doc.metadata.get('source','Unknown file')
                page = doc.metadata.get('page', 'Unknown page')
                print(f'[{i}] {source_file} - page {page}')
                st.markdown(f"**[{i}]** {source_file} — page {page}")


            st.chat_message('assistant').markdown(res)

            st.session_state.messages.append({'role':'assistant','content':res, 'sources':sources})
        except Exception as e:
            st.error(f"Error: {str(e)}")

if __name__ == "__main__":
    main()