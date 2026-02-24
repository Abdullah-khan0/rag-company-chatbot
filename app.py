# rag_chat.py
import os
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_groq import ChatGroq

# Load API keys
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
if not groq_api_key:
    raise ValueError("❌ Create a .env file with GROQ_API_KEY=your_key")

# Initialize LLM
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
    groq_api_key=groq_api_key
)

# ---------- Documents ----------
documents = [
    # HR Policies (Dummy / Alrouf context)
    Document(
        page_content=(
            "Annual leave policy: All full-time employees at Alrouf Lighting receive 24 days of paid annual leave per year. "
            "Leave accrues at 2 days per month. Unused leave up to 10 days can be carried forward to the next year. "
            "Employees must submit leave requests at least 3 business days in advance. "
            "Emergency leave can be applied retroactively within 2 business days. "
            "Work from home policy: Employees can work remotely up to 2 days per week. "
            "Monday and Thursday are mandatory in-office days. "
            "Reimbursement policy: Business travel expenses are reimbursed within 10 business days."
        ),
        metadata={"source": "hr_policies_alrouf.pdf", "category": "HR"}
    ),

    # Tech / Engineering (Dummy / Alrouf context)
    Document(
        page_content=(
            "Tech stack overview: Alrouf Lighting's internal systems use Python 3.11 and FastAPI for backend services. "
            "We use PostgreSQL 15 for databases and Redis for caching. "
            "Front-end applications are built with React 18 and TypeScript. "
            "Deployment runs on Docker containers hosted on AWS ECS with auto-scaling. "
            "CI/CD pipelines use GitHub Actions. "
            "Code review guidelines: Each pull request requires at least 2 approvals before merging, with reviews completed within 24 hours. "
            "All tests must pass in CI before merging."
        ),
        metadata={"source": "tech_docs_alrouf.md", "category": "Engineering"}
    ),

    # Products / Offerings (Dummy / Alrouf context)
    Document(
        page_content=(
            "Alrouf Lighting offers a range of LED lighting solutions for commercial, industrial, and aviation applications. "
            "Product tiers: Starter plan includes 50 LED fixtures with basic support. "
            "Professional plan includes 200 fixtures, priority support, and API integration for smart control. "
            "Enterprise plan is custom-designed, with unlimited fixtures, dedicated account manager, and 24/7 support. "
            "Refund policy: Full refund within 14 days of delivery; prorated refunds for annual service agreements thereafter."
        ),
        metadata={"source": "product_info_alrouf.pdf", "category": "Product"}
    ),

    # Company Culture (Arabic)
    Document(
        page_content=(
            "قيم الشركة: تعمل شركة Alrouf Lighting وفق خمس قيم أساسية: "
            "هوس العملاء — كل قرار يبدأ بالعميل؛ "
            "الميل للعمل — نفضل التحرك بسرعة والتكرار؛ "
            "الشفافية الجذرية — تحديثات الشركة تُشارك ربع سنويًا؛ "
            "عقلية الملكية — الجميع يتصرف كأنه مؤسس؛ "
            "التعلم المستمر — يحصل كل موظف على 5000 دولار سنويًا للدورات والكتب والمؤتمرات. "
            "طقوس الفريق: اجتماع بدء الأسبوع يوم الاثنين، غداء تعليمي يوم الأربعاء، عروض يوم الجمعة. "
            "اجتماعات شهرية مع المدير التنفيذي، هاكاثون سنوي في ديسمبر."
        ),
        metadata={"source": "culture_handbook_alrouf_ar.pdf", "category": "Culture_AR"}
    ),
]

# ---------- Split into chunks ----------
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    length_function=len
)
chunks = text_splitter.split_documents(documents)

# ---------- Embeddings ----------
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/distiluse-base-multilingual-cased-v2",
    model_kwargs={"device": "cpu"}  # or "cuda" if GPU available
)

# ---------- Vector store ----------
vectorstore = FAISS.from_documents(chunks, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# ---------- Prompt ----------
def format_docs(docs):
    formatted = []
    for doc in docs:
        source = doc.metadata.get('source', 'unknown')
        formatted.append(f"[Source: {source}]\n{doc.page_content}")
    return "\n\n".join(formatted)

rag_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful company assistant. Answer questions using ONLY the provided context.

Rules:
- Answer based ONLY on the context below
- If the answer is not in the context, say: "I don't have that information in my knowledge base."
- Always cite the source document
- Be concise and specific"""),
    ("human", """Context:
{context}

Question: {question}

Answer:""")
])

# ---------- RAG function ----------
def rag_with_sources(question):
    docs = retriever.invoke(question)
    context = format_docs(docs)
    prompt_messages = rag_prompt.format_messages(context=context, question=question)
    answer = llm.invoke(prompt_messages).content
    sources = list(set(f"{d.metadata['source']} ({d.metadata['category']})" for d in docs))
    return answer, sources

# ---------- CLI loop ----------
def interactive_rag():
    print("\n" + "="*60)
    print("COMPANY KNOWLEDGE BASE — RAG CHATBOT")
    print("="*60)
    print("Ask anything about company policies, tech, or product.")
    print("Type 'quit' to exit.\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ['quit', 'exit', 'bye']:
            print("\nGoodbye!")
            break
        if not user_input:
            continue
        try:
            answer, sources = rag_with_sources(user_input)
            print(f"\nAnswer: {answer}")
            print(f"Sources: {', '.join(sources)}\n")
        except Exception as e:
            print(f"Error: {e}\n")

if __name__ == "__main__":
    interactive_rag()