import re
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_SIZE = 512
CHUNK_OVERLAP = 50


def clean_text(text: str) -> str:
    """Remove junk from raw PDF text."""
    text = re.sub(r"-\n", "", text)       # fix hyphenated line breaks
    text = re.sub(r"\n{2,}", "\n", text)  # collapse multiple newlines
    text = re.sub(r" {2,}", " ", text)    # collapse multiple spaces
    return text.strip()


def chunk_documents(pages: list[dict]) -> list[dict]:
    """
    Take pages from ingestion, clean the text, split into chunks.
    Each chunk keeps the page number and the source metadata.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " ", ""]
    )

    chunks = []
    for page in pages:
        cleaned = clean_text(page["text"])
        splits = splitter.split_text(cleaned)

        for split in splits:
            chunks.append({
                "text": split,
                "page": page["page"],
                "source": page["source"]
            })

    print(f"Split into {len(chunks)} chunks")
    return chunks
