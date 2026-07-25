from transformers import AutoTokenizer, AutoModel
#AutoTokenizer = converts text into something model understands (tokenization)
#AutoModel = loads the model weights and architecture
import torch
import torch.nn.functional as F

import os
import shutil
from dotenv import load_dotenv

load_dotenv()

#import logging
from rag.logger import get_logger
logger = get_logger("embeddings")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "mixedbread-ai/mxbai-embed-large-v1")
QUERY_PREFIX = os.getenv("QUERY_PREFIX", "Represent this sentence for searching relevant passages: ")

print(f"Loading embedding model: {EMBEDDING_MODEL}")
tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)
model = AutoModel.from_pretrained(EMBEDDING_MODEL)
model.eval()
print("Embedding model ready")


def _embed(texts: list[str]) -> list[list[float]]:
    """Core embedding function: tokenise, run model, pool, normalise."""
    inputs = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512
    )
    with torch.no_grad():
        outputs = model(**inputs)

    # CLS token pooling.Take the first token's embedding
    embeddings = outputs.last_hidden_state[:, 0]

    # L2 normalise so cosine similarity works correctly
    embeddings = F.normalize(embeddings, p=2, dim=1)
    return embeddings.tolist()


def embed_chunks(chunks: list[dict]) -> list[list[float]]:
    """Embed a list of chunk dicts. No prefix needed for document chunks."""
    texts = [chunk["text"] for chunk in chunks]
    embeddings = _embed(texts)
    logger.info(f"Loading embedding model: {EMBEDDING_MODEL}")
    logger.info("Embedding model ready")
    return embeddings


def embed_query(query: str) -> list[float]:
    """
    Embed a user query with the mxbai retrieval prefix.
    This prefix is specific to mxbai and improves retrieval quality.
    """
    prefixed = QUERY_PREFIX + query
    return _embed([prefixed])[0]
