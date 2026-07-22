from fastapi import FastAPI, Request, UploadFile, File, Form
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
import os
import shutil
from dotenv import load_dotenv

from datetime import datetime

load_dotenv()

UPLOAD_DIR = os.getenv("UPLOAD_DIR", "documents")
VECTOR_DB_DIR = os.getenv("VECTOR_DB_DIR", "vector_db")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(VECTOR_DB_DIR, exist_ok=True)

from rag.ingestion import load_pdf
from rag.chunking import chunk_documents
from rag.embeddings import embed_chunks, embed_query
from rag.chroma_store import store_embeddings, query_store
from rag.generation import generate_answer
from rag.reranking import rerank_chunks

#import logging 
from rag.logger import get_logger
logger = get_logger("main")

app = FastAPI()
templates = Jinja2Templates(directory="templates")

# Serve static files (CSS, JS) from templates directory
app.mount("/static", StaticFiles(directory="templates"), name="static")

def cleanup():
    """Clean up uploaded files and vector store on shutdown."""
    if os.path.exists(UPLOAD_DIR):
        shutil.rmtree(UPLOAD_DIR)
        print(f"Delted {UPLOAD_DIR} directory")

    if os.path.exists(VECTOR_DB_DIR):
        shutil.rmtree(VECTOR_DB_DIR)
        print(f"Deleted {VECTOR_DB_DIR} directory")

@app.on_event("shutdown")
def on_shutdown():
    """runs cleanup when the app is shut down"""
    cleanup()

#UI
@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


#Get Uploaded Files
@app.get("/files")
def get_files():
    files = []
    if os.path.exists(UPLOAD_DIR):
        files = [f for f in os.listdir(UPLOAD_DIR) if f.endswith('.pdf')]
    return {"files": files}


#PDF upload
@app.post("/upload")
def upload_pdf(file: UploadFile = File(...)):
    path = f"{UPLOAD_DIR}/{file.filename}"
    logger.info(f"Upload received: {file.filename}")
    with open(path, "wb") as f:
        f.write(file.file.read())

    pages = load_pdf(path)
    chunks = chunk_documents(pages)
    embeddings = embed_chunks(chunks)
    store_embeddings(chunks, embeddings)

    logger.info(f"Ingested {len(chunks)} chunks from {file.filename}")
    return {"message": "PDF uploaded and ingested", "chunks": len(chunks), "filename": file.filename}


#Chat endpoint
@app.post("/chat")
def chat(question: str = Form(...)):
    logger.info(f"Chat request received | question={question!r}")

    #inject file list
    uploaded_files = [f for f in os.listdir(UPLOAD_DIR) if f.endswith('.pdf')] if os.path.exists(UPLOAD_DIR) else []
    file_context = f"The following files have been uploaded: {', '.join(uploaded_files)}" if uploaded_files else "No files have been uploaded."
    logger.debug(f"Uploaded files context: {file_context}")

    try:
        query_vec = embed_query(question)
        chunks = query_store(query_vec)
        logger.debug(f"Retrieved {len(chunks)} chunks from store")
    except Exception as e:
        logger.error(f"Error querying store: {e}")
        chunks = []

    # Check if we have relevant matches
    # If no chunks or all chunks have poor relevance (distance > 0.5), use general LLM mode
    if not chunks or len(chunks) == 0:
        logger.warning("No matching documents found, using general LLM mode")
        answer = generate_answer(f"{file_context}\n\n{question}", use_context_only=False)
        return {"answer": answer, "sources": []}
    
    # Check average relevance of matches
    avg_distance = sum(c["distance"] for c in chunks) / len(chunks)
    if avg_distance > 0.6:
        logger.debug(f"Time: {datetime.now()}")
        logger.debug(f"Weak document matches (avg distance: {avg_distance}), using general LLM mode")
        answer = generate_answer(f"{file_context}\n\n{question}", use_context_only=False)
        return {"answer": answer, "sources": []}
        
    # Rerank chunks to improve relevance
    chunks = rerank_chunks(question, chunks)
    logger.debug(f"After reranking: {len(chunks)} chunks remain")

    if not chunks:
        logger.debug(f"Time: {datetime.now()}")
        logger.warning("No chunks after reranking, falling back to general LLM")
        answer = generate_answer(f"{file_context}\n\n{question}", use_context_only=False)
        return {"answer": answer}
    
    # Check if the best chunk after reranking is still too weak
    best_chunk_distance = chunks[0].get("distance", 1.0)
    logger.debug(f"Time: {datetime.now()}")
    logger.debug(f"Top chunk after reranking: page {chunks[0]['page']} with distance {best_chunk_distance}")
    
    if best_chunk_distance > 0.5:
        logger.debug(f"Time: {datetime.now()}")
        logger.debug(f"Best match still weak (distance: {best_chunk_distance}), using general LLM mode")
        answer = generate_answer(f"{file_context}\n\n{question}", use_context_only=False)
        return {"answer": answer, "sources": []}

    # Use RAG with context from reranked documents
    context = "\n\n".join([c["text"] for c in chunks])
    logger.info(f"Answering with RAG.")
    prompt = f"""
You are a helpful assistant.
Answer ONLY using the context below.

File Context:
{file_context}

Context:
{context}

Question: {question}
"""

    answer = generate_answer(prompt, use_context_only=True)
    logger.debug(f"Generated answer length: {len(answer)} characters")
    return {
        "answer": answer,
        "sources": [{"page": c["page"], "source": c["source"]} for c in chunks]
    }