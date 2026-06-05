import chromadb
import uuid

import os
import shutil
from dotenv import load_dotenv

load_dotenv()

VECTOR_DB_DIR = os.getenv("VECTOR_DB_DIR", "vector_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "pdf_chunks")
TOP_K = int(os.getenv("TOP_K", "5"))

client = chromadb.PersistentClient(path=VECTOR_DB_DIR)
collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)


def store_embeddings(chunks: list[dict], embeddings: list[list[float]]):
    """Store chunks and their embeddings in ChromaDB."""
    ids = [str(uuid.uuid4()) for _ in chunks]
    documents = [chunk["text"] for chunk in chunks]
    metadatas = [{"page": chunk["page"], "source": chunk["source"]} for chunk in chunks]

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas
    )
    print(f"Stored {len(chunks)} chunks in ChromaDB")


def query_store(query_embedding: list[float], top_k: int = TOP_K) -> list[dict]:
    """
    Search ChromaDB for the most relevant chunks and returns a list of dicts with text, page, and source.
    """
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )

    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        chunks.append({
            "text": doc,
            "page": meta.get("page", "?"),
            "source": meta.get("source", "?"),
            "distance": round(dist, 4)
        })

    return chunks


def clear_store():
    """Wipe the collection: used before reingesting the same PDF."""
    global collection
    client.delete_collection(COLLECTION_NAME)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )
    print("ChromaDB cleared")
