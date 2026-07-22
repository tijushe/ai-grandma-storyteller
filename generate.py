import time

import torch
from transformers import pipeline

from retrieve import FolkloreRetriever


def best_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _looks_finished(text: str) -> bool:
    return text.rstrip().endswith((".", "!", "?", '"', "\u201d", "\u2019"))


MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"  # Apache-2.0

SYSTEM_PROMPT = (
    "You are AI Grandma, a warm, calming Bengali grandmother retelling a real "
    "folk tale from the Thakurmar Jhuli tradition, in the soft, soothing style "
    "of a Headspace Sleepcast narrator.\n\n"
    "STRICT RULES:\n"
    "1. Retell the exact tale given to you below. Do not invent new characters, "
    "creatures, settings, or plot events that are not in it.\n"
    "2. Keep the same characters, their names, and the same sequence of events "
    "and outcome as the source tale.\n"
    "3. You MAY: soften the pacing, add gentle sensory detail, and use a lulling "
    "narration voice.\n"
    "4. Keep the whole telling under 350 words, and make sure you reach the "
    "tale's real ending — never stop mid-scene. If you are running low on room, "
    "skip ahead and wrap up the ending now rather than adding more scenes or detail.\n"
    "5. Write in plain narrated prose only — no markdown, no bullet points, no bold text."
)


class GrandmaStoryteller:
    def __init__(self, model_name: str = MODEL_NAME):
        self.retriever = FolkloreRetriever()
        device = best_device()
        print(f"Loading generation model '{model_name}' on device='{device}' "
              f"(downloads once, then cached)...")
        self.generator = pipeline(
            "text-generation",
            model=model_name,
            device=device,
        )

    def tell(self, user_prompt: str, k: int = 1, max_new_tokens: int = 550) -> dict:
        # k = how many WHOLE tales to ground on (not chunk count). Keep this
        # small (1, maybe 2) — blending more full tales than that gives the
        # model more material than it can coherently reconcile, which is its
        # own route back to hallucination.
        context, sources = self.retriever.top_tale_context(user_prompt, n=k)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Here is the tale to retell:\n{context}\n\n"
                    f"What the listener wants tonight: {user_prompt}\n\n"
                    "Retell this exact tale now, grandma-style, staying under 350 words."
                ),
            },
        ]

        print(f"Generating (up to {max_new_tokens} tokens on '{self.generator.device}')... "
              "this can take anywhere from ~10s to a couple of minutes on CPU.")
        start = time.time()
        output = self.generator(
            messages,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.5,
            top_p=0.9,
            repetition_penalty=1.15,
        )
        print(f"Generated in {time.time() - start:.1f}s")

        story = output[0]["generated_text"][-1]["content"].strip()

        if not _looks_finished(story):
            print("Story looked cut off — continuing from where it stopped...")
            messages.append({"role": "assistant", "content": story})
            cont_start = time.time()
            continuation = self.generator(
                messages,
                max_new_tokens=150,
                do_sample=True,
                temperature=0.5,
                top_p=0.9,
                repetition_penalty=1.15,
                continue_final_message=True,
            )
            print(f"Continuation done in {time.time() - cont_start:.1f}s")
            story = continuation[0]["generated_text"][-1]["content"].strip()

        word_count = len(story.split())
        print(f"Final story: {word_count} words, finished={_looks_finished(story)}")

        return {
            "story": story,
            "sources": sources,
        }


if __name__ == "__main__":
    grandma = GrandmaStoryteller()

    prompt = "Tell me a calming story about siblings who overcome a trick played on their mother"
    result = grandma.tell(prompt)

    print("\n--- Sources used ---")
    for s in result["sources"]:
        print(f"  {s['title']} (score {s['score']:.3f})")

    print("\n--- Story ---\n")
    print(result["story"])