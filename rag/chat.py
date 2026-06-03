from embeddings import embed_query
from chroma_store import query_store
from generation import generate_answer


def build_prompt(question: str, chunks: list[dict]) -> str:
    """Format retrieved chunks + question into a Llama 3.2 prompt."""
    context = "\n\n".join([chunk["text"] for chunk in chunks])

    return f"""<|system|>
You are a helpful assistant. Answer the question using only the context provided below.
If the answer is not in the context, say "I don't have enough information to answer that."

<|user|>
Context:
{context}

Question: {question}

<|assistant|>"""


def chat():
    print("\nRAG ChatBot")
    print("Type your question and press Enter. Type 'exit' to quit.\n")
    print("-" * 50)

    while True:
        question = input("\nYou: ").strip()

        if not question:
            continue

        if question.lower() in ("exit", "quit", "q"):
            print("Goodbye")
            break

        # step 1 — embed the question
        query_vec = embed_query(question)

        # step 2 — retrieve relevant chunks
        chunks = query_store(query_vec)

        if not chunks:
            print("RAG: No relevant content found in the document.")
            continue

        # step 3 — build prompt with context
        prompt = build_prompt(question, chunks)

        # step 4 — generate answer
        print("\nRAG: ", end="", flush=True)
        answer = generate_answer(prompt)
        print(answer)

        # show sources
        pages = sorted(set(chunk["page"] for chunk in chunks))
        print(f"\n[Sources: pages {pages}]")


if __name__ == "__main__":
    chat()
