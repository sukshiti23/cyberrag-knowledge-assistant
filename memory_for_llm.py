# STEP 1
"""
- Extracting the data from the databases
- Creating the data chunks
- Defining the Embedding model
- Store the data chunks in the Vector database
"""

# Importing the dependencies
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Loading the raw PDF
DATA_PATH = "data/"

def load_files(data):
    loader = DirectoryLoader(data,
                             glob='*.pdf',
                             loader_cls = PyPDFLoader
                             )
    docs = loader.load() # load and extract
    return docs

documents = load_files(DATA_PATH)
# print(len(documents))

# Creating the chunks
def create_chunks(extracted_data):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size = 500,
        chunk_overlap = 50
    )
    text_chunks = text_splitter.split_documents(extracted_data)
    return text_chunks
text_chunks = create_chunks(documents)
# print(len(text_chunks))

# Create an Embedding model
def create_embedding_model():
    embedding_model = HuggingFaceEmbeddings(
        model_name = "sentence-transformers/all-MiniLM-L6-v2"
    )
    return embedding_model

embedding_model = create_embedding_model()

# Store the data chunks into Vector database - FAISS
DB_FAISS_PATH = "vectorstore/db_faiss"
db = FAISS.from_documents(text_chunks,embedding_model)
db.save_local(DB_FAISS_PATH)