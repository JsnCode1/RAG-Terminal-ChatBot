# RAG-Terminal-ChatBot
Upload a PDF and ask questions about it from the terminal.

## Stack

- **Embeddings** — `mixedbread-ai/mxbai-embed-large-v1`
- **Vector Store** — ChromaDB (persistent to `vector_db/`)
- **LLM** — `meta-llama/Llama-3.2-3B-Instruct`

## Setup

```bash
# 1. create environment
python version 3.12>


# 2. install packages
pip install -r requirements.txt

# 3. login to huggingface (needed for Llama 3.2)
hf auth login
```

## Usage

```bash
# step 1 — set PDF path in ingest.py then run
python ingest.py

# step 2 — start chatting
python chat.py
```

## Project Structure

```
rag-terminal/
├── ingest.py         ← run once per PDF
├── chat.py           ← ask questions
├── ingestion.py      ← load PDF pages
├── chunking.py       ← split into chunks
├── embeddings.py     ← mxbai embeddings
├── chroma_store.py   ← ChromaDB store + retrieve
├── generation.py     ← Llama 3.2 inference
├── documents/        ← put your PDFs here
└── vector_db/        ← ChromaDB persists here
```

## Notes

- Run `ingest.py` once per PDF — vectors persist to disk
- To switch PDFs, change `PDF_PATH` in `ingest.py` and re-run it
- Old vectors are cleared automatically on each ingest
