# STEP 2
"""
- Load the environment variables
- Set up the LLM
- Set the system prompt
- Load the saved FAISS database
- Build a Q&A chain
- Invoking the chain
"""

# Importing the dependencies
import os
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEndpoint, HuggingFaceEmbeddings, ChatHuggingFace
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")
print("Token loaded:", HF_TOKEN[:8] + "..." if HF_TOKEN else "NONE")

# Setting up environment variables
HF_TOKEN = os.environ.get("HF_TOKEN")
HF_REPO_ID = "deepseek-ai/DeepSeek-V4-Flash-0731"

# Set up the LLM
def load_llm(hf_repo_id, hf_token):
    llm = HuggingFaceEndpoint(
        repo_id = hf_repo_id,
        huggingfacehub_api_token=hf_token,
        max_new_tokens=1536,
        temperature=0.5,
        task="conversational"
    )
    chat_model = ChatHuggingFace(llm=llm)
    return chat_model

# System Prompt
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
qa_prompt = ChatPromptTemplate.from_messages([
    ("system",SYSTEM_PROMPT),
    ("human","{input}")
])

# Define an embedding model to embed the queries
embedding_model = HuggingFaceEmbeddings(
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
)
# Load the saved FAISS database
DB_FAISS_PATH = "vectorstore/db_faiss"
db = FAISS.load_local(
    DB_FAISS_PATH, 
    embedding_model,
    allow_dangerous_deserialization=True
)

# Create a Q&A chain
llm = load_llm(HF_REPO_ID, HF_TOKEN)
combine_docs_chain = create_stuff_documents_chain(llm, qa_prompt)
retriever = db.as_retriever(search_kwargs = {'k':6})
qa_chain = create_retrieval_chain(retriever, combine_docs_chain)

# Invoking the Q&A chain
user_query = input("Your prompt here: ")
response = qa_chain.invoke({'input':user_query})
sources = response['context']

print("Results: ", response['answer'])

# citation based answers
print("Sources: ")

for i,doc in enumerate(sources, 1):
    source_file = doc.metadata.get('source','Unknown file')
    page = doc.metadata.get('page', 'Unknown page')
    print(f'[{i}] {source_file} - page {page}')
