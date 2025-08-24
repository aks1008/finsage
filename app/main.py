import os
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from app.services.pdf_service import PDFService
from app.services.pii_service import PIIService
from app.services.embedding_service import EmbeddingService
from app.services.rag_service import RAGService
from app.services.faiss_service import FAISSService
from app.services.langchain_service import LangchainService
from app.utils.config import settings

from starlette.concurrency import run_in_threadpool

app = FastAPI(
    title="Finsage AI Analysis Backend",
    description="AI-powered PDF analysis with PII scrubbing, embeddings, and RAG using Gemini.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

pdf_service = PDFService()
pii_service = PIIService()
embedding_service = EmbeddingService()
faiss_service = FAISSService()
rag_service = RAGService(embedding_service, faiss_service)
langchain_service = LangchainService()

@app.post("/upload_pdf")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    # Extract text
    text, meta = await pdf_service.extract_text(file)
    # PII Scrubbing
    clean_text, pii_map = pii_service.scrub(text)
    # Chunking
    chunks = embedding_service.chunk_text(clean_text)
    # Embeddings
    embeddings = await embedding_service.create_embeddings(chunks)
    # Store in FAISS
    faiss_id = faiss_service.store_embeddings(embeddings, chunks, meta)
    return {"faiss_id": faiss_id, "chunks": len(chunks), "pii_map": pii_map}


# Agentic endpoint: combines Wikipedia, PDF vector DB, and Gemini LLM
@app.get("/agentic_ask")
async def agentic_ask(query: str = Query(...), faiss_id: str = Query(...)):
    """
    Use a Langchain agent to answer a question, leveraging Wikipedia, PDF vector DB, and Gemini LLM.
    """
    # Load vectorstore from FAISS
    index, chunks, meta = faiss_service.load_index(faiss_id)
    from langchain.vectorstores.faiss import FAISS
    from langchain.docstore.document import Document
    # Rebuild vectorstore for agent
    docs = [Document(page_content=chunk) for chunk in chunks]
    vectorstore = FAISS(index, langchain_service.embedding, docs)
    # Use agentic approach
    answer = await run_in_threadpool(langchain_service.agentic_answer, query, vectorstore)
    return {"answer": answer}

@app.delete("/delete_vectors")
async def delete_vectors(faiss_id: str = Query(...)):
    faiss_service.delete_index(faiss_id)
    return {"status": "deleted", "faiss_id": faiss_id}

@app.get("/health")
def health():
    return {"status": "ok"}
