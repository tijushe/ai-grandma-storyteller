# AI Grandma: Folklore Storyteller with RAG

A rebuild of an earlier GPT-Neo + gTTS story generator (`fun project for a course Computational Creativity`)into a retrieval-augmented generation (RAG) pipeline: instead of a generic
fantasy prompt, the model is grounded in real Thakurmar Jhuli folk tales
before it narrates.

Pipeline: folklore corpus -> chunk + embed -> FAISS vector store -> user
picks a theme -> semantic retrieval -> local LLM narration (grounded in the
retrieved tale) -> gTTS audio -> playback in a Streamlit app.

Runs entirely on your own machine with free, open-weight models. No API
key required.

## How it works

1. `corpus/` holds full folk tales as plain text with a metadata header.
2. `build_index.py` splits each tale into paragraph chunks, embeds them
   with `sentence-transformers/all-MiniLM-L6-v2` (384-dim vectors), and
   writes a FAISS `IndexFlatIP` index to `vector_store/`.
3. `retrieve.py` embeds the user's request and runs cosine-similarity
   search against that index. Two retrieval modes: `context_for()` returns
   matching chunks (used for the "sources" preview in the UI), and
   `top_tale_context()` returns the entire matched tale (used for
   generation, so the LLM sees full context instead of disconnected
   fragments).
4. `generate.py` loads `Qwen/Qwen2.5-1.5B-Instruct` via Hugging Face
   `transformers`, auto-selects the fastest available device (`mps` on
   Apple Silicon, `cuda` if present, `cpu` otherwise), and generates a
   retelling constrained to the retrieved tale's characters and plot. If
   a generation stops mid-sentence, one follow-up call continues it from
   the exact cutoff point (`continue_final_message=True`).
5. `narrate.py` sends the finished story to gTTS and saves an `.mp3`.
6. `app.py` is the Streamlit front end: pick an accent and how many tales
   to ground on, type a request, generate, then narrate.

## Project layout