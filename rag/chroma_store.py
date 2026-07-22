import chromadb
import uuid

import os
import shutil
from dotenv import load_dotenv

load_dotenv()

#import logging
from rag.logger import get_logger
logger = get_logger("chroma_store")

VECTOR_DB_DIR = os.getenv("VECTOR_DB_DIR", "vector_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "pdf_chunks")
# Retrieve a wider candidate set before cross-encoder reranking.
TOP_K = int(os.getenv("TOP_K", "15"))
logger.info(f"Initializing ChromaDB client with directory: {VECTOR_DB_DIR}")

client = chromadb.PersistentClient(path=VECTOR_DB_DIR)
collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)
logger.info(f"ChromaDB collection '{COLLECTION_NAME}' ready")


def store_embeddings(chunks: list[dict], embeddings: list[list[float]]):
    logger.debug(f"Storing {len(chunks)} chunks into ChromaDB")
    """Store chunks and their embeddings in ChromaDB."""
    ids = [str(uuid.uuid4()) for _ in chunks]
    documents = [chunk["text"] for chunk in chunks]
    metadatas = [{"page": chunk["page"], "source": chunk["source"]} for chunk in chunks]

    try:
        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas
        )
        logger.info(f"Stored {len(chunks)} chunks in ChromaDB")
    except Exception as e:
        logger.error(f"Error storing embeddings: {e}")
        print(f"Error storing embeddings: {e}")


def query_store(query_embedding: list[float], top_k: int = TOP_K) -> list[dict]:
    logger.debug(f"Querying ChromaDB for top {top_k} chunks")
    """
    Search ChromaDB for the most relevant chunks and returns a list of dicts with text, page, and source.
    """
    try:
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )
    except Exception as e:
        logger.error(f"ChromaDB query failed: {e}", exc_info=True)
        raise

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

    logger.debug(f"Query returned {len(chunks)} chunks")
    return chunks


def clear_store():
    global collection
    count_before = collection.count()
    logger.warning(f"Clearing ChromaDB collection '{COLLECTION_NAME}' ({count_before} chunks will be deleted)")
    """Wipe the collection: used before reingesting the same PDF."""

    client.delete_collection(COLLECTION_NAME)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )
    logger.info("ChromaDB cleared")
    print("ChromaDB cleared")
