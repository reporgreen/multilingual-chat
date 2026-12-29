"""Web UI. Run with: streamlit run app.py"""
import streamlit as st

import rag

st.set_page_config(page_title="Multilingual Document Chat")
st.title("Ask your documents, in your language")


@st.cache_resource(show_spinner="Loading embedding model...")
def embedder():
    return rag.load_embedder()


state = st.session_state
state.setdefault("messages", [])
state.setdefault("index", None)
state.setdefault("chunks", [])

with st.sidebar:
    files = st.file_uploader("Upload PDF or TXT files", type=["pdf", "txt"],
                             accept_multiple_files=True)
    language = st.selectbox("Answer language",
                            ["Auto", "English", "Tamil", "Hindi", "Telugu", "Malayalam"])
    if st.button("Process documents", disabled=not files):
        with st.spinner("Reading documents..."):
            state.index, state.chunks = rag.build_index(files, embedder())
        state.messages = []
        if state.index is None:
            st.error("No text found. Scanned PDFs need OCR first.")
        else:
            st.success(f"Ready: {len(state.chunks)} chunks indexed.")

for m in state.messages:
    st.chat_message(m["role"]).markdown(m["content"])

if state.index is None:
    st.info("Upload documents and click Process documents to start.")

question = st.chat_input("Type your question", disabled=state.index is None)
if question:
    st.chat_message("user").markdown(question)
    hits = rag.search(question, state.index, state.chunks, embedder())
    with st.chat_message("assistant"):
        try:
            reply = st.write_stream(rag.answer(question, hits, language))
        except Exception as e:
            reply = f"Could not reach the model. Is Ollama running? Details: {e}"
            st.error(reply)
        with st.expander("Sources"):
            for h in hits:
                st.caption(f"{h['source']}, page {h['page']}")
                st.text(h["text"][:300])
    state.messages += [{"role": "user", "content": question},
                       {"role": "assistant", "content": reply}]
