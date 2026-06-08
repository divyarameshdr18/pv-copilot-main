"""Settings page — configure the vector database, embedding model, and RAG engine.

Writes to settings_store (settings.json), which the Analyze page and the API read.
"""
from __future__ import annotations

import streamlit as st

import config
from src import rag_langchain, vector_store
from src.settings_store import load_settings, save_settings
from src.ui_theme import hero, inject_theme

st.set_page_config(page_title="PV Copilot · Settings", page_icon="⚙️", layout="wide")
inject_theme()
hero("Settings", "Choose the vector database, embedding model, and RAG engine. "
                 "Changes apply to every new analysis.", pills=["Runtime config"])

settings = load_settings()
faiss_models = vector_store.available_models()

# --- diagnostics ---
st.markdown("#### System diagnostics")
d1, d2, d3, d4 = st.columns(4)
d1.metric("Groq LLM", "available" if config.llm_available() else "fallback")
d2.metric("FAISS models", len(faiss_models))
d3.metric("LangChain", "ready" if rag_langchain.langchain_available() else "no")
d4.metric("Vector Store Type", "FAISS CPU")

st.divider()

st.markdown("#### LLM — Groq API key")
if config.llm_available():
    st.success("Groq API key is configured.")
else:
    st.warning("No Groq key — using the rule-based fallback.")
with st.form("groq_key_form", clear_on_submit=True):
    new_key = st.text_input("Set / replace Groq API key", type="password",
                            placeholder="gsk_...")
    if st.form_submit_button("🔑 Save & verify key") and new_key.strip():
        config.set_groq_key(new_key.strip())
        from src import llm
        llm._client_for.cache_clear()
        try:
            llm.chat("test", "Reply with: OK", max_tokens=5)
            st.success("Key saved to .env and verified — Groq is live.")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Key saved but verification failed: {exc}")
        st.rerun()

st.divider()

with st.form("settings_form"):
    st.markdown("#### Vector database")
    st.radio(
        "Backend", options=["faiss"],
        index=0,
        horizontal=True,
        help="FAISS = local file index. Milvus is disabled."
    )

    st.markdown("#### Embedding model")
    model_keys = list(config.EMBEDDING_MODELS)
    built = set(vector_store.available_models())
    model = st.selectbox(
        "Model", options=model_keys,
        index=model_keys.index(settings["embedding_model"])
        if settings["embedding_model"] in model_keys else 0,
        format_func=lambda k: config.EMBEDDING_MODELS[k]["label"]
        + ("  ✅ built" if k in built else "  ⏳ not built"),
    )

    st.markdown("#### RAG engine")
    engines = ["Native"] + (["LangChain"] if rag_langchain.langchain_available() else [])
    engine = st.radio(
        "Engine", options=engines,
        index=engines.index(settings["rag_engine"]) if settings["rag_engine"] in engines else 0,
        horizontal=True,
    )

    # Top-K kept functional but hidden for simplicity; flip to expose the slider.
    SHOW_TOPK = False
    if SHOW_TOPK:
        top_k = st.slider("Similar cases to retrieve (Top-K)", 1, 15, int(settings["top_k"]))
    else:
        top_k = int(settings["top_k"])

    if st.form_submit_button("💾 Save settings", type="primary"):
        new = save_settings({
            "vector_backend": "faiss", "embedding_model": model,
            "rag_engine": engine, "top_k": top_k,
        })
        st.success("Settings saved.")
        st.json(new)

st.divider()
with st.expander("ℹ️ How to build an index for the selected model"):
    st.code(
        "# Build FAISS index for all-MiniLM-L6-v2:\n"
        "python scripts/build_index.py\n",
        language="powershell",
    )
