# Company Knowledge Base – RAG Chatbot  
Retrieval-Augmented Generation (RAG) using LangChain + Groq + FAISS

---

## Overview

This project is a CLI-based **RAG (Retrieval-Augmented Generation) chatbot** that answers company-related questions using a private knowledge base.

It uses:

- **LangChain**
- **Groq (LLaMA 3.3 70B)**
- **FAISS Vector Database**
- **HuggingFace Embeddings**
- **Python**

The chatbot retrieves relevant company documents and generates accurate answers with source citations.

---

## Architecture

```
User Question
      ↓
Retriever (FAISS)
      ↓
Relevant Chunks
      ↓
Groq LLM (LLaMA 3.3 70B)
      ↓
Answer + Sources
```

---

##  Project Structure

```
rag_chat.py        # Main RAG chatbot script
.env               # API key file (NOT pushed to GitHub)
README.md          # Documentation
```

---

##  Tech Stack

- Python 3.10+
- LangChain
- Groq API
- FAISS
- HuggingFace Embeddings
- python-dotenv

### Embedding Model Used

```
sentence-transformers/distiluse-base-multilingual-cased-v2
```

This model supports **English and Arabic queries**.

---

##  Installation Guide

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name
```

---

### 2️⃣ Create Virtual Environment

```bash
python -m venv venv
```

Activate:

**Windows**
```bash
venv\Scripts\activate
```

**Mac/Linux**
```bash
source venv/bin/activate
```

---

### 3️⃣ Install Dependencies

```bash
pip install langchain langchain-core langchain-community langchain-huggingface langchain-groq faiss-cpu sentence-transformers python-dotenv
```

---

### 4️⃣ Add Groq API Key

Create a file named `.env` in the root folder:

```
GROQ_API_KEY=your_actual_groq_api_key
```

Get your API key from:
https://console.groq.com/

⚠️ Important:
- Do NOT push `.env` to GitHub
- Add `.env` to your `.gitignore`

---

## ▶️ Run the Application

```bash
python rag_chat.py
```

You will see:

```
============================================================
COMPANY KNOWLEDGE BASE — RAG CHATBOT
============================================================
Ask anything about company policies, tech, or product.
Type 'quit' to exit.
```

---

##  Example Questions

### HR
- How many days of annual leave do employees get?
- Which days are mandatory in the office?
- Can unused leave be carried forward?

### Engineering
- What backend language is used?
- Which database is used?
- How many approvals are required for a PR?

### Product
- What does the Professional plan include?
- What is the refund policy?

### Arabic
- كم عدد أيام الإجازة السنوية؟
- ما هي سياسة الاسترداد؟
- ما هي القيم الأساسية للشركة؟

---

##  How It Works

### 1. Documents
Company knowledge is stored as `Document` objects.

### 2. Text Splitting
Documents are split into smaller chunks using:

```
RecursiveCharacterTextSplitter
```

### 3. Embeddings
Each chunk is converted into vector embeddings using:

```
distiluse-base-multilingual-cased-v2
```

### 4. Vector Store
Embeddings are stored in:

```
FAISS
```

### 5. Retrieval
Top 3 relevant chunks are retrieved for each query.

### 6. LLM Generation
Groq LLaMA 3.3 70B generates answers using only the retrieved context.

If information is not found, the system replies:

```
"I don't have that information in my knowledge base."
```

---

## Security Notes

- API keys stored in `.env`
- `.env` should be ignored using `.gitignore`
- LLM answers only from provided context
- No external data sources are used

---

## Future Improvements

- Convert to FastAPI REST API
- Add persistent FAISS storage
- Add PDF upload ingestion
- Add Streamlit or React UI
- Deploy with Docker
- Deploy on AWS / GCP

---
