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

    with open(path, "wb") as f:
        f.write(file.file.read())

    pages = load_pdf(path)
    chunks = chunk_documents(pages)
    embeddings = embed_chunks(chunks)
    store_embeddings(chunks, embeddings)

    return {"message": "PDF uploaded and ingested", "chunks": len(chunks), "filename": file.filename}


#Chat endpoint
@app.post("/chat")
def chat(question: str = Form(...)):
    try:
        query_vec = embed_query(question)
        chunks = query_store(query_vec)
    except Exception as e:
        print(f"Error querying store: {e}")
        chunks = []

    # Check if we have relevant matches
    # If no chunks or all chunks have poor relevance (distance > 0.5), use general LLM mode
    if not chunks or len(chunks) == 0:
        print("No matching documents found, using general LLM mode")
        answer = generate_answer(question, use_context_only=False)
        return {"answer": answer, "sources": []}
    
    # Check average relevance of matches
    avg_distance = sum(c["distance"] for c in chunks) / len(chunks)
    if avg_distance > 0.5:
        print(f"Time: {datetime.now()}")
        print(f"Weak document matches (avg distance: {avg_distance}), using general LLM mode")
        answer = generate_answer(question, use_context_only=False)
        return {"answer": answer, "sources": []}
        
    # Rerank chunks to improve relevance
    chunks = rerank_chunks(question, chunks)
    
    if not chunks:
        print("No chunks after reranking, using general LLM mode")
        answer = generate_answer(question, use_context_only=False)
        return {"answer": answer}
    
    # Check if the best chunk after reranking is still too weak
    best_chunk_distance = chunks[0].get("distance", 1.0)
    print(f"Top chunk after reranking: page {chunks[0]['page']} with distance {best_chunk_distance}")
    
    if best_chunk_distance > 0.5:
        print(f"Best match still weak (distance: {best_chunk_distance}), using general LLM mode")
        answer = generate_answer(question, use_context_only=False)
        return {"answer": answer, "sources": []}

    # Use RAG with context from reranked documents
    context = "\n\n".join([c["text"] for c in chunks])

    prompt = f"""
You are a helpful assistant.
Answer ONLY using the context below.

Context:
{context}

Question: {question}
"""

    answer = generate_answer(prompt, use_context_only=True)

    return {
        "answer": answer,
        "sources": [{"page": c["page"], "source": c["source"]} for c in chunks]
    }