import shutil

import pandas as pd
import streamlit as st

from src.config import DATA_DIR, GEMINI_MODEL, GOOGLE_API_KEY, MAX_HISTORY_MESSAGES
from src.rag_pipeline import answer, ingest_file, ingest_folder
from src.text_splitter import HOTEL_NAMES
from src.vector_store import count, reset

st.set_page_config(page_title="Grand Horizon Assistant", page_icon="🏨", layout="wide")
st.title("🏨 Grand Horizon Hotel Assistant")
st.caption("Sample / fictional data for a student RAG project.")

HOTEL_OPTIONS = {"Grand Horizon Chennai": "chennai", "Grand Horizon Bangalore": "bangalore",
                 "Grand Horizon Mumbai": "mumbai", "Compare all properties": "all"}
ROLE_OPTIONS = {"Guest": "guest", "Employee": "employee"}

# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Settings")
    hotel_label = st.selectbox("Property", list(HOTEL_OPTIONS))
    role_label = st.radio("I am a...", list(ROLE_OPTIONS))
    hotel_id, role = HOTEL_OPTIONS[hotel_label], ROLE_OPTIONS[role_label]

    if not GOOGLE_API_KEY:
        st.error("GOOGLE_API_KEY missing. Create a .env file (see .env.example).")
    else:
        st.success(f"Gemini ready ({GEMINI_MODEL})")

    st.divider()
    st.subheader("Knowledge base")
    st.write(f"Chunks indexed: **{count()}**")
    if st.button("Index / refresh documents"):
        with st.spinner("Indexing..."):
            st.session_state.ingest = ingest_folder()
        st.rerun()
    if st.button("Rebuild index from scratch"):
        with st.spinner("Rebuilding..."):
            reset()
            st.session_state.ingest = ingest_folder()
        st.rerun()

    if role == "employee":  # only staff can add documents
        st.divider()
        st.subheader("Upload documents")
        up_target = st.selectbox("Save into", ["chennai", "bangalore", "mumbai", "employee_sop"])
        files = st.file_uploader("PDF / DOCX / TXT", type=["pdf", "docx", "txt"], accept_multiple_files=True)
        if files and st.button("Add to knowledge base"):
            rows = []
            for f in files:
                dest = DATA_DIR / up_target / f.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(f.getbuffer())
                rows.append(ingest_file(dest))
            st.session_state.ingest = rows
            st.rerun()

    st.divider()
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

# ---------------- first-run indexing ----------------
if count() == 0:
    with st.spinner("First run: indexing documents (the embedding model downloads once, ~1 min)..."):
        st.session_state.ingest = ingest_folder()
    st.rerun()

if st.session_state.get("ingest"):
    with st.expander("Ingestion status", expanded=False):
        st.dataframe(pd.DataFrame(st.session_state.ingest), use_container_width=True)

# ---------------- chat ----------------
# Changing role or property wipes the chat so earlier answers can never leak across roles.
ctx = (role, hotel_id)
if st.session_state.get("ctx") != ctx:
    st.session_state.ctx = ctx
    st.session_state.messages = []


def show_rewrite(rewritten):
    if rewritten:
        st.caption(f"🔎 Searched as: {rewritten}")


def show_sources(sources):
    with st.expander(f"Sources ({len(sources)})"):
        for i, s in enumerate(sources, 1):
            m = s["metadata"]
            st.markdown(f"**[{i}] {m['source']}** - page {m['page']} - {HOTEL_NAMES.get(m['hotel_id'], m['hotel_id'])} "
                        f"(distance {s['distance']:.2f})")
            st.caption(s["text"][:350] + ("..." if len(s["text"]) > 350 else ""))


st.info(f"**Property:** {hotel_label}  |  **Role:** {role_label}")
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        show_rewrite(msg.get("rewritten"))
        if msg.get("sources"):
            show_sources(msg["sources"])

if q := st.chat_input("Ask a question, e.g. What time is check-in?"):
    # Memory: only messages from THIS role + property chat are used (chat is cleared on any switch).
    history = [{"role": m["role"], "content": m["content"]}
               for m in st.session_state.messages if m.get("ctx") == ctx][-MAX_HISTORY_MESSAGES:]
    st.session_state.messages.append({"role": "user", "content": q, "ctx": ctx})
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            res = answer(q, role, hotel_id, history)
        st.markdown(res["answer"])
        show_rewrite(res["rewritten_query"])
        if res["sources"]:
            show_sources(res["sources"])
    st.session_state.messages.append({"role": "assistant", "content": res["answer"], "sources": res["sources"],
                                      "rewritten": res["rewritten_query"], "ctx": ctx})
