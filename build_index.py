"""
STEP 2: Build the vector store.

What this script does, in plain terms:
  1. Reads every .txt file in corpus/ (each one is one folklore tale).
  2. Splits each tale into paragraph-sized "chunks" — this is the unit
     we'll retrieve later. Chunking matters because if you embedded a
     whole 1200-word story as a single vector, a query about one small
     detail ("siblings turned into flowers") would get diluted by
     everything else in the story. Paragraph-level chunks keep each
     vector focused on one beat of the plot.
  3. Turns each chunk into a numeric vector ("embedding") using a small
     sentence-transformers model. Similar meaning -> similar vector.
  4. Stores all the vectors in a FAISS index (a fast nearest-neighbour
     search structure) and saves the chunk text + metadata alongside it,
     so at retrieval time we can go from "closest vectors" back to
     "actual story text to show/feed the LLM."

Run this once (and again any time you add new tales to corpus/):
    python build_index.py

Output:
    vector_store/index.faiss   <- the FAISS vector index
    vector_store/chunks.json   <- the chunk text + metadata, same order as the index
"""

import json
import re
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

CORPUS_DIR = Path(__file__).parent / "corpus"
STORE_DIR = Path(__file__).parent / "vector_store"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # small (~80MB), fast on CPU, 384-dim vectors


def parse_tale(path: Path) -> dict:
    """Split a corpus .txt file into its header metadata and body text.

    Files look like:
        Title: ...
        Tradition: ...
        Source: ...
        <blank line>
        <story text, paragraphs separated by blank lines>
    """
    raw = path.read_text(encoding="utf-8").strip()
    lines = raw.split("\n")

    meta = {"title": path.stem, "tradition": "Unknown", "source": ""}
    body_start = 0
    for i, line in enumerate(lines):
        if line.startswith("Title:"):
            meta["title"] = line.split("Title:", 1)[1].strip()
        elif line.startswith("Tradition:"):
            meta["tradition"] = line.split("Tradition:", 1)[1].strip()
        elif line.startswith("Source:"):
            meta["source"] = line.split("Source:", 1)[1].strip()
        elif line.strip() == "" and i > 0:
            body_start = i + 1
            break

    body = "\n".join(lines[body_start:]).strip()
    return {**meta, "body": body, "file": path.name}


def chunk_paragraphs(text: str, min_words: int = 40) -> list[str]:
    """Split into paragraphs; merge short paragraphs into the next one
    so every chunk carries enough context to be useful on its own."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, buffer = [], ""
    for p in paras:
        buffer = (buffer + " " + p).strip() if buffer else p
        if len(buffer.split()) >= min_words:
            chunks.append(buffer)
            buffer = ""
    if buffer:
        if chunks:
            chunks[-1] += " " + buffer
        else:
            chunks.append(buffer)
    return chunks


def main():
    tale_files = sorted(CORPUS_DIR.glob("*.txt"))
    if not tale_files:
        raise SystemExit(f"No .txt files found in {CORPUS_DIR}")

    print(f"Loading embedding model '{EMBEDDING_MODEL}' (downloads once, then cached)...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    all_chunks = []  # list of dicts: {text, title, tradition, source, file, chunk_id}
    for path in tale_files:
        tale = parse_tale(path)
        for i, chunk_text in enumerate(chunk_paragraphs(tale["body"])):
            all_chunks.append({
                "text": chunk_text,
                "title": tale["title"],
                "tradition": tale["tradition"],
                "source": tale["source"],
                "file": tale["file"],
                "chunk_id": i,
            })
        print(f"  {tale['file']}: {i + 1} chunks  ({tale['title']})")

    print(f"\nEmbedding {len(all_chunks)} chunks...")
    texts = [c["text"] for c in all_chunks]
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)

    # Normalize vectors so inner-product search == cosine similarity search.
    faiss.normalize_L2(embeddings)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings.astype(np.float32))

    STORE_DIR.mkdir(exist_ok=True)
    faiss.write_index(index, str(STORE_DIR / "index.faiss"))
    with open(STORE_DIR / "chunks.json", "w", encoding="utf-8") as f:
        json.dump({"model": EMBEDDING_MODEL, "chunks": all_chunks}, f, indent=2, ensure_ascii=False)

    print(f"\nSaved index with {index.ntotal} vectors to {STORE_DIR}/")


if __name__ == "__main__":
    main()
