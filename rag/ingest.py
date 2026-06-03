from ingestion import load_pdf
from chunking import chunk_documents
from embeddings import embed_chunks
from chroma_store import store_embeddings, clear_store

PDF_PATH = "documents/Project_Nebula_Doc.pdf"

if __name__ == "__main__":
    print(f"\nIngesting: {PDF_PATH}\n")

    # clear old data so you don't get duplicate chunks
    clear_store()

    print("Step 1/4 — Loading PDF...")
    pages = load_pdf(PDF_PATH)

    print("\nStep 2/4 — Chunking...")
    chunks = chunk_documents(pages)

    print("\nStep 3/4 — Embedding...")
    embeddings = embed_chunks(chunks)

    print("\nStep 4/4 — Storing in ChromaDB...")
    store_embeddings(chunks, embeddings)

    print(f"\nDone — {len(chunks)} chunks stored and ready to query\n")
