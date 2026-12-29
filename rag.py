"""RAG logic: read documents -> chunk -> embed -> search -> answer."""
import os

import faiss
import ollama
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "intfloat/multilingual-e5-small"  # supports 100+ languages
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:3b")


def load_embedder():
    return SentenceTransformer(EMBED_MODEL)


def read_file(file):
    """Return a list of (page_number, text) from a PDF or TXT upload."""
    if file.name.lower().endswith(".pdf"):
        pages = PdfReader(file).pages
        return [(i, p.extract_text() or "") for i, p in enumerate(pages, 1)]
    return [(1, file.getvalue().decode("utf-8", errors="ignore"))]


def chunk(text, size=800, overlap=150):
    step = size - overlap
    return [text[i:i + size] for i in range(0, len(text), step)
            if text[i:i + size].strip()]


def build_index(files, embedder):
    chunks = []
    for f in files:
        for page, text in read_file(f):
            chunks += [{"text": c, "source": f.name, "page": page} for c in chunk(text)]
    if not chunks:
        return None, []
    vectors = embedder.encode([f"passage: {c['text']}" for c in chunks],
                              normalize_embeddings=True)
    index = faiss.IndexFlatIP(vectors.shape[1])  # cosine similarity
    index.add(vectors)
    return index, chunks


def search(question, index, chunks, embedder, k=4):
    q = embedder.encode([f"query: {question}"], normalize_embeddings=True)
    _, ids = index.search(q, min(k, len(chunks)))
    return [chunks[i] for i in ids[0]]


def answer(question, hits, language):
    """Stream the LLM answer, grounded only in the retrieved chunks."""
    context = "\n\n".join(f"[{h['source']} p.{h['page']}] {h['text']}" for h in hits)
    target = "the same language as the question" if language == "Auto" else language
    system = (f"Answer only from the context. Reply in {target}. "
              "If the context does not contain the answer, say you don't know.")
    stream = ollama.chat(
        model=LLM_MODEL,
        stream=True,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
    )
    for part in stream:
        yield part["message"]["content"]
