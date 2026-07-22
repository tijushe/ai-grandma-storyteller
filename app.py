import streamlit as st

from generate import GrandmaStoryteller
from narrate import narrate

st.set_page_config(page_title="AI Grandma", page_icon="grandma_icon.png")

# st.image("grandma_icon.png", width=80)
st.title("AI Grandma")
st.caption(
    "A calming, audio-first storyteller grounded in real Thakurmar Jhuli folklore. "
    "Tell her what kind of story you'd like tonight."
)


@st.cache_resource(show_spinner="Waking up Grandma (loading models, first run only)...")
def load_storyteller():
    return GrandmaStoryteller()


with st.sidebar:
    st.header("Preferences")
    tradition = st.selectbox(
        "Folklore tradition",
        ["Thakurmar Jhuli (Bengali)"],  # more traditions can be added to corpus/ later
        disabled=True,
        help="More folklore traditions coming soon ...",
    )
    accent = st.selectbox("Narration accent", ["com", "uk", "us", "au"], index=1)
    num_sources = st.slider(
        "How many whole tales to ground the story in", 1, 2, 1,
        help="Kept small on purpose: the local LLM is small too, and giving it "
             "more full tales than it can coherently juggle just invites it to "
             "blend/hallucinate. 1 gives the most faithful retelling.",
    )

st.subheader("What kind of story do you want tonight?")
example_prompts = [
    "A story about siblings who overcome a cruel trick played on their mother",
    "A brave princess who goes on a dangerous journey alone",
    "Brothers who outwit demons using their wits, not just swords",
    "A story about a hidden truth finally coming to light",
]
prompt = st.text_input("Your request", placeholder=example_prompts[0])
cols = st.columns(len(example_prompts))
for col, ex in zip(cols, example_prompts):
    if col.button(ex[:24] + "...", help=ex):
        prompt = ex

if st.button("Tell me a story", type="primary", disabled=not prompt):
    grandma = load_storyteller()
    with st.spinner("Grandma is remembering the old stories..."):
        result = grandma.tell(prompt, k=num_sources)

    st.session_state["story"] = result["story"]
    st.session_state["sources"] = result["sources"]

if "story" in st.session_state:
    with st.expander("Grounded in these whole tales", expanded=False):
        for s in st.session_state["sources"]:
            st.markdown(f"**{s['title']}** (relevance {s['score']:.2f})")
            preview = s["text"][:500] + ("..." if len(s["text"]) > 500 else "")
            st.caption(preview)
            st.divider()

    st.subheader("Your story")
    st.write(st.session_state["story"])

    if st.button("Narrate this story"):
        with st.spinner("Recording narration..."):
            audio_path = narrate(st.session_state["story"], accent=accent)
        st.audio(audio_path)