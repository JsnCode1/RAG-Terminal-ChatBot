from sentence_transformers import CrossEncoder
import os
from dotenv import load_dotenv

load_dotenv()

RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L6-v2")
RERANK_TOP_K = int(os.getenv("RERANK_TOP_K", "3"))

print(f"Loading reranker model: {RERANKER_MODEL}")
model = CrossEncoder(RERANKER_MODEL)
print("Reranker model ready")


def rerank_chunks(question: str, chunks: list[dict], top_k: int = RERANK_TOP_K) -> list[dict]:
    """
    Rerank chunks using a cross-encoder model.
    Takes initial retrieved chunks and scores them based on relevance to the question.
    Returns top-k chunks after reranking.
    """
    if not chunks:
        return []

    # Prepare pairs: (question, chunk_text) for cross-encoder
    pairs = [[question, chunk["text"]] for chunk in chunks]

    # Get scores from cross-encoder (higher is better)
    scores = model.predict(pairs)

    # Add scores to chunks
    for chunk, score in zip(chunks, scores):
        chunk["rerank_score"] = float(score)

    # Sort by rerank score (descending) and keep top-k
    reranked = sorted(chunks, key=lambda x: x["rerank_score"], reverse=True)[:top_k]

    print(f"Reranked {len(chunks)} chunks → top {len(reranked)} by relevance")
    return reranked
