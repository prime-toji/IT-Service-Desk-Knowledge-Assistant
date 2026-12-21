import streamlit as st

from src.core import answer, ingest, vector_store
from src.gemini import GeminiSelector, SENSITIVE, configured_key

st.set_page_config(page_title="IT Service Desk Knowledge Assistant", page_icon="🛠️")
st.title("IT Service Desk Knowledge Assistant")
st.caption("Demo knowledge base · Support guidance only")


@st.cache_resource
def get_store():
    store = vector_store()
    if not store.get(limit=1, include=[])["ids"]:
        ingest(store)
    return store


@st.cache_resource
def get_selector():
    return GeminiSelector(configured_key())


def display_result(result):
    st.markdown(result["answer"])
    st.caption(f"{result['category'].title()} · {result['mode'].title()}")
    if result["mode"] == "local fallback":
        st.warning("Gemini could not complete this request. The answer uses local document retrieval.")
    with st.expander("Sources consulted"):
        if not result["passages"]:
            st.write("No relevant results found.")
        for passage in result["passages"]:
            st.write(passage["reference"])
            st.caption(passage["excerpt"])


try:
    store = get_store()
    key_present = bool(configured_key())
except Exception as exc:
    st.error(f"Startup failed ({type(exc).__name__}). Check the local index and knowledge base folder.")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.history = []

with st.sidebar:
    mode = st.radio("Answer mode", ["Gemini", "Local"], index=0 if key_present else 1)
    if mode == "Gemini" and not key_present:
        st.warning("Add a Gemini key to .env or api key.txt, then restart the app.")
    if st.button("Re-index documents"):
        try:
            update = ingest(store)
            st.success(f"{update['chunks']} passages. {update['changed']} changed and {update['removed']} removed files.")
            if update["skipped"]:
                st.warning("Files without extractable text: " + ", ".join(update["skipped"]))
        except Exception as exc:
            st.error(f"Indexing failed ({type(exc).__name__}). Check the edited source files.")
    if st.button("Start new topic"):
        st.session_state.messages.clear()
        st.session_state.history.clear()
        st.rerun()
    st.caption("Keep passwords, verification codes, and personal information out of questions.")

for question, result in st.session_state.messages:
    with st.chat_message("user"):
        st.text(question)
    with st.chat_message("assistant"):
        display_result(result)

if question := st.chat_input("Ask about VPN, Wi-Fi, passwords, MFA, or support", max_chars=600):
    if SENSITIVE.search(question):
        st.warning("Remove credentials or personal details and ask again.")
        st.stop()
    with st.chat_message("user"):
        st.text(question)
    with st.chat_message("assistant"), st.spinner("Searching approved documents..."):
        try:
            selector = get_selector() if mode == "Gemini" and key_present else None
            result = answer(question, history=st.session_state.history, store=store, llm=selector)
        except Exception as exc:
            st.error(f"The request could not be completed ({type(exc).__name__}). Try again.")
        else:
            display_result(result)
            st.session_state.history[:] = [{"topic": result["topic"]}] if result["status"] == "answered" else []
            st.session_state.messages.append((question, result))
