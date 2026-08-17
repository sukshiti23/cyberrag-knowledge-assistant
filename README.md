# 🛡️ CyberRAG — AI-Powered Cybersecurity Knowledge Assistant

> **Retrieve Knowledge. Understand Risks. Strengthen Security.**

CyberRAG is an AI-powered Retrieval-Augmented Generation (RAG) application designed to answer cybersecurity-related questions using a curated knowledge base of cybersecurity documents.

Instead of relying only on the language model's general knowledge, CyberRAG retrieves relevant information from the provided cybersecurity documents and uses that context to generate grounded answers.

---

## 🚀 Features

- 🔎 **Semantic Search** using FAISS
- 🧠 **Hugging Face Embeddings** for document and query embeddings
- 🤖 **DeepSeek** for answer generation
- 📚 **Retrieval-Augmented Generation (RAG)**
- 📄 Answers grounded in the uploaded cybersecurity documents
- 🔗 Displays the retrieved source documents and page numbers
- 🛡️ Designed to reduce hallucinations by restricting answers to retrieved context
- 💬 Interactive chat interface using Streamlit
- ⚡ Cached resources for improved application performance

---

## 🧠 How CyberRAG Works

CyberRAG follows a Retrieval-Augmented Generation pipeline:

```text
                    User Question
                          │
                          ▼
                Hugging Face Embeddings
                          │
                          ▼
                    FAISS Vector DB
                          │
                          ▼
              Retrieve Relevant Documents
                          │
                          ▼
                 Retrieved Context
                          │
                          ▼
                    DeepSeek LLM
                          │
                          ▼
                   Generated Answer
                          │
                          ▼
                Source References