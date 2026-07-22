import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

STORE_DIR = Path(__file__).parent / "vector_store"


class FolkloreRetriever:
    def __init__(self):
        index_path = STORE_DIR / "index.faiss"
        chunks_path = STORE_DIR / "chunks.json"
        if not index_path.exists():
            raise FileNotFoundError(
                "No vector store found. Run `python build_index.py` first."
            )
        self.index = faiss.read_index(str(index_path))
        data = json.loads(chunks_path.read_text(encoding="utf-8"))
        self.chunks = data["chunks"]
        self.model = SentenceTransformer(data["model"])

    def search(self, query: str, k: int = 3) -> list[dict]:
        vec = self.model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(vec)
        scores, idx = self.index.search(vec.astype(np.float32), k)
        results = []
        for score, i in zip(scores[0], idx[0]):
            if i == -1:
                continue
            chunk = dict(self.chunks[i])
            chunk["score"] = float(score)
            results.append(chunk)
        return results

    def context_for(self, query: str, k: int = 3) -> tuple[str, list[dict]]:
        """Chunk-level context — good for a quick 'here's what matched'
        preview in the UI, but NOT what we hand the LLM for generation
        (see top_tale_context below for why)."""
        results = self.search(query, k=k)
        context = "\n\n".join(f"[{r['title']}] {r['text']}" for r in results)
        return context, results

    def top_tale_context(self, query: str, n: int = 1) -> tuple[str, list[dict]]:
        """Retrieve WHOLE tales, not fragmented paragraphs, for generation.

        Chunk-level search is great for precision (STEP 3), but handing a
        small LLM a few disconnected paragraphs plucked from the middle
        of a story invites it to invent connective tissue to fill the
        gaps -- exactly the hallucination RAG is supposed to prevent.
        Since this corpus is only a handful of complete tales, it's cheap
        and far safer to find the best-matching tale(s) via chunk search,
        then reassemble and hand over the ENTIRE tale as grounding.
        """
        hits = self.search(query, k=8)  # cast a wide net across chunks first

        seen_titles = []
        for h in hits:
            if h["title"] not in seen_titles:
                seen_titles.append(h["title"])
            if len(seen_titles) >= n:
                break

        tales = []
        for title in seen_titles:
            title_chunks = sorted(
                (c for c in self.chunks if c["title"] == title),
                key=lambda c: c["chunk_id"],
            )
            full_text = " ".join(c["text"] for c in title_chunks)
            best_score = max(h["score"] for h in hits if h["title"] == title)
            tales.append({
                "title": title,
                "tradition": title_chunks[0]["tradition"],
                "source": title_chunks[0]["source"],
                "text": full_text,
                "score": best_score,
            })

        context = "\n\n".join(f"=== {t['title']} ===\n{t['text']}" for t in tales)
        return context, tales


if __name__ == "__main__":
    retriever = FolkloreRetriever()

    test_queries = [
        "a story about siblings who were turned into flowers",
        "a princess who has to be brave and go on a dangerous journey alone",
        "brothers who outwit demons at night",
        "a hidden truth is revealed through a magical bird",
    ]

    for q in test_queries:
        print(f"\nQuery: {q!r}")
        for r in retriever.search(q, k=2):
            preview = r["text"][:140].replace("\n", " ")
            print(f"  [{r['score']:.3f}] {r['title']} — {preview}...")