import os
import sys
import importlib
from typing import List

import streamlit as st


st.set_page_config(
    page_title="RAG Assistant",
    page_icon="💬",
    layout="wide",
)

st.markdown(
        """
        <style>
            .block-container {max-width: 1100px; padding-top: 2rem;}
            /* Chat bubble subtle styling */
            [data-testid="stChatMessage"] {border: 1px solid #e5e7eb; border-radius: 12px; padding: 0.6rem 0.8rem; margin-bottom: 0.6rem;}
            [data-testid="stChatMessage"] pre {background: #0b1220; color: #e2e8f0;}
            /* Streamlit widgets tweaks */
            .stSlider > div[data-baseweb="slider"] { margin-top: 0.5rem; }
        </style>
        """,
        unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_rag():
    """Import and return vector_store and generate_response from rag_modules.

    We import lazily so Streamlit can show a spinner while heavy work (ingestion/indexing) runs.
    """
    module_dir = os.path.join(os.path.dirname(__file__), "rag_modules", "langraph", "src")
    if module_dir not in sys.path:
        sys.path.append(module_dir)

    with st.spinner("Initializing vector store and loading LLM… (first run may take a bit) "):
        chroma_db = importlib.import_module("chroma_db")
        llm = importlib.import_module("llm")
        vector_store = getattr(chroma_db, "vector_store")
        generate_response = getattr(llm, "generate_response")
    return vector_store, generate_response


def render_header():
    left, right = st.columns([1, 1])
    with left:
        st.markdown("""
        <div style="display:flex; align-items:center; gap:10px;">
            <span style="font-size:1.6rem;">💠</span>
            <h2 style="margin:0;">RAG Assistant</h2>
        </div>
        <div style="color:#6b7280; margin-top:4px;">Ask questions answered from your local documents.</div>
        """, unsafe_allow_html=True)
    with right:
        st.markdown("""
        <div style="text-align:right; color:#6b7280;">
            <small>Powered by Chroma + Ollama</small>
        </div>
        """, unsafe_allow_html=True)


def init_state():
    if "messages" not in st.session_state:
        st.session_state.messages = []  # each: {role: 'user'|'assistant', content: str, sources?: list}


def sidebar_settings():
    with st.sidebar:
        st.header("Settings")
        k = st.slider("Top-k chunks", min_value=1, max_value=10, value=5, step=1)
        show_sources = st.toggle("Show sources", value=True)
        st.divider()
        if st.button("Clear conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
        st.divider()
        st.markdown("""
        <small style='color:#6b7280;'>Tip: First run will ingest/sync your documents. Subsequent runs are faster.</small>
        """, unsafe_allow_html=True)
    return k, show_sources


def message_avatar(role: str) -> str:
    return "🧑‍💻" if role == "user" else "🤖"


def main():
    render_header()
    init_state()
    top_k, show_sources = sidebar_settings()

    vector_store, generate_response = get_rag()

    # Chat history
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"], avatar=message_avatar(msg["role"])):
                st.markdown(msg["content"])  # main content
                # Optional sources display under assistant messages
                if msg.get("role") == "assistant" and show_sources and msg.get("sources"):
                    with st.expander("Sources", expanded=False):
                        for i, d in enumerate(msg["sources"], start=1):
                            meta = d.metadata or {}
                            source = meta.get("source") or meta.get("path") or meta.get("file") or "Unknown"
                            page = meta.get("page")
                            loc = f" (p.{page})" if page is not None else ""
                            st.markdown(f"- {i}. {source}{loc}")

    # Input
    user_input = st.chat_input("Ask about your documents…")
    if user_input:
        # Show user message immediately
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user", avatar=message_avatar("user")):
            st.markdown(user_input)

        # Assistant typing…
        with st.chat_message("assistant", avatar=message_avatar("assistant")):
            with st.spinner("Thinking…"):
                try:
                    docs = vector_store.similarity_search(user_input, k=int(top_k))
                    context = "\n\n".join(doc.page_content for doc in docs)
                    answer = generate_response(context=context, query=user_input)
                except Exception as e:
                    answer = f"Error: {str(e)[:300]}"
                    docs = []
                st.markdown(answer)
                # Save assistant message + sources
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": docs,
                })
                if show_sources and docs:
                    with st.expander("Sources", expanded=False):
                        for i, d in enumerate(docs, start=1):
                            meta = d.metadata or {}
                            source = meta.get("source") or meta.get("path") or meta.get("file") or "Unknown"
                            page = meta.get("page")
                            loc = f" (p.{page})" if page is not None else ""
                            snippet = (d.page_content[:300] + "…") if len(d.page_content or "") > 300 else (d.page_content or "")
                            st.markdown(f"**{i}. {source}{loc}**\n\n> {snippet}")


if __name__ == "__main__":
    main()
