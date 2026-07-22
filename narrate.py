"""
STEP 5: Narration — turn the generated story text into audio.

Uses gTTS (Google Text-to-Speech), same library as your original
cc_final_project.py. It needs an internet connection at run time (it
calls Google's TTS service), but no API key.

Run this directly for a quick test:
    python narrate.py
"""

from pathlib import Path

from gtts import gTTS

# gTTS doesn't do separate "male/female" voices like the original project's
# speak() implied (gTTS only offers one voice per language/accent) — the
# accent options below are real, the gender option is kept only so the
# Streamlit UI still has a voice-preference control, matching your original
# project's UX. If you want true gendered voices later, swap this module
# for a library like edge-tts or pyttsx3.
ACCENT_TLDS = {
    "com": "com",   # standard/US-leaning English
    "uk": "co.uk",  # British English
    "us": "us",     # American English
    "au": "com.au", # Australian English
}


def narrate(text: str, out_path: str = "story_narration.mp3", accent: str = "com") -> str:
    tld = ACCENT_TLDS.get(accent, "com")
    tts = gTTS(text=text, lang="en", tld=tld, slow=False)
    tts.save(out_path)
    return out_path


if __name__ == "__main__":
    sample = (
        "Once, in a kingdom by a slow green river, a queen waited seven "
        "years for a child who would come home as seven flowers."
    )
    path = narrate(sample, "test_narration.mp3", accent="uk")
    print(f"Saved narration to {Path(path).resolve()}")
