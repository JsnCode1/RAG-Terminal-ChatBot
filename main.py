from fastapi import FastAPI, Request, UploadFile, File, Form
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
import os
os.makedirs("documents", exist_ok=True)
os.makedirs("vector_db", exist_ok=True)

from rag.ingestion import load_pdf
from rag.chunking import chunk_documents
from rag.embeddings import embed_chunks, embed_query
from rag.chroma_store import store_embeddings, query_store
from rag.generation import generate_answer

app = FastAPI()
templates = Jinja2Templates(directory="templates")

# Serve static files (CSS, JS) from templates directory
app.mount("/static", StaticFiles(directory="templates"), name="static")

UPLOAD_DIR = "documents"
os.makedirs(UPLOAD_DIR, exist_ok=True)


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
        print(f"Weak document matches (avg distance: {avg_distance}), using general LLM mode")
        answer = generate_answer(question, use_context_only=False)
        return {"answer": answer}

    # Otherwise, use RAG with context from documents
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