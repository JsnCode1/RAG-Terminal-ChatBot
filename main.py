from fastapi import FastAPI, Request, UploadFile, File, Form, HTTPException
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
import os
import shutil
import time
from dotenv import load_dotenv

load_dotenv()

UPLOAD_DIR = os.getenv("UPLOAD_DIR", "documents")
VECTOR_DB_DIR = os.getenv("VECTOR_DB_DIR", "vector_db")
RATE_LIMIT_ENABLED = os.getenv("RATE_LIMIT_ENABLED", "true").lower() == "true"
RATE_LIMIT_REQUESTS = int(os.getenv("RATE_LIMIT_REQUESTS", "10"))
RATE_LIMIT_WINDOW_SECONDS = int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "10"))
# Most cross-encoder models produce raw scores that can be negative,
# so a threshold of 0.0 is usually too strict for relevance gating.
RERANK_SCORE_THRESHOLD = float(os.getenv("RERANK_SCORE_THRESHOLD", "-10.0"))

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
app.state.rate_limit_store = {}

# Serve static files (CSS, JS) from templates directory
app.mount("/static", StaticFiles(directory="templates"), name="static")


def check_rate_limit(request: Request) -> None:
    """Simple in-memory rate limiting for local use."""
    if not RATE_LIMIT_ENABLED:
        logger.info("Rate limiting disabled")
        return

    client_key = request.client.host if request.client else "unknown"
    now = time.monotonic()
    history = app.state.rate_limit_store.setdefault(client_key, [])

    history[:] = [ts for ts in history if now - ts < RATE_LIMIT_WINDOW_SECONDS]
    if len(history) >= RATE_LIMIT_REQUESTS:
        logger.warning(
            "Rate limit exceeded for client %s: %s requests in %s seconds",
            client_key,
            len(history),
            RATE_LIMIT_WINDOW_SECONDS,
        )
        raise HTTPException(status_code=429, detail="Too many requests. Please slow down.")

    history.append(now)
    logger.info(
        "Rate limit check passed for client %s: %s/%s requests in window",
        client_key,
        len(history),
        RATE_LIMIT_REQUESTS,
    )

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


#PDF uploadpwd
@app.post("/upload")
def upload_pdf(request: Request, file: UploadFile = File(...)):
    check_rate_limit(request)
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
def chat(request: Request, question: str = Form(...)):
    check_rate_limit(request)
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

    # Distance is used for candidate retrieval only. The cross-encoder below
    # makes the final relevance ordering.
    if not chunks:
        logger.warning("No matching documents found, using general LLM mode")
        answer = generate_answer(f"{file_context}\n\n{question}", use_context_only=False)
        return {"answer": answer, "sources": []}

    # Rerank chunks to improve relevance
    chunks = rerank_chunks(question, chunks)
    logger.debug(f"After reranking: {len(chunks)} chunks remain")

    logger.debug(
        f"Top reranked chunk: page {chunks[0]['page']} "
        f"with score {chunks[0]['rerank_score']:.4f}"
    )

    # Use the cross-encoder score as the relevance gate. Unlike vector
    # distance, this score evaluates the question and chunk together.
    best_rerank_score = chunks[0]["rerank_score"]
    if best_rerank_score < RERANK_SCORE_THRESHOLD:
        logger.info(
            "No sufficiently relevant document context found "
            f"(score {best_rerank_score:.4f} < threshold "
            f"{RERANK_SCORE_THRESHOLD:.4f}); using general LLM mode"
        )
        answer = generate_answer(
            f"{file_context}\n\n{question}",
            use_context_only=False,
        )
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