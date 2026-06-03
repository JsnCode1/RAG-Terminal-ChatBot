import pypdf

def load_pdf(path: str) -> list[dict]:
    """
    Load a PDF and return a list of dicts with text and page number.
    Each dict = one page.
    """
    reader = pypdf.PdfReader(path)
    pages = []

    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text and text.strip():  # skip blank pages
            pages.append({
                "text": text,
                "page": i + 1,
                "source": path
            })

    print(f"Loaded {len(pages)} pages from {path}")
    return pages
