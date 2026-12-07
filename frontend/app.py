"""
Minimal, modern Streamlit frontend for the Intelligent Document Assistant.

Communicates exclusively with the FastAPI backend over HTTP, keeping the UI
completely decoupled from the RAG engine (so React/Next.js can replace it later).
"""

import os
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8001").rstrip("/")

st.set_page_config(
    page_title="Document Assistant",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Minimal, Modern Custom CSS ---
st.markdown(
    """
    <style>
    /* Clean typography & page background */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }

    /* Hide default Streamlit menu & footer */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    [data-testid="stToolbar"] {visibility: hidden;}

    /* Main container spacing */
    .block-container {
        max-width: 860px;
        padding-top: 2.2rem;
        padding-bottom: 5rem;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #f8fafc;
        border-right: 1px solid #e2e8f0;
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.5rem;
    }

    /* Status pill */
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 6px 12px;
        border-radius: 9999px;
        font-size: 0.78rem;
        font-weight: 500;
        margin-bottom: 0.75rem;
    }
    .status-ok {
        background-color: #ecfdf5;
        color: #065f46;
        border: 1px solid #a7f3d0;
    }
    .status-warn {
        background-color: #fffbeb;
        color: #92400e;
        border: 1px solid #fde68a;
    }
    .status-err {
        background-color: #fef2f2;
        color: #991b1b;
        border: 1px solid #fecaca;
    }
    .dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        display: inline-block;
    }
    .dot-ok { background-color: #10b981; }
    .dot-warn { background-color: #f59e0b; }
    .dot-err { background-color: #ef4444; }

    /* Hero header */
    .app-title {
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        color: #0f172a;
        margin-bottom: 0.25rem;
    }
    .app-subtitle {
        font-size: 0.95rem;
        color: #64748b;
        margin-bottom: 1.75rem;
    }

    /* Document item card in sidebar */
    .doc-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 0.65rem 0.8rem;
        margin-bottom: 0.5rem;
    }
    .doc-name {
        font-size: 0.84rem;
        font-weight: 600;
        color: #1e293b;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .doc-meta {
        font-size: 0.74rem;
        color: #64748b;
        margin-top: 2px;
    }

    /* Source citation card */
    .source-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 3px solid #3b82f6;
        border-radius: 8px;
        padding: 0.7rem 0.9rem;
        margin-bottom: 0.5rem;
    }
    .source-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.8rem;
        font-weight: 600;
        color: #1e293b;
        margin-bottom: 0.3rem;
    }
    .source-badge {
        background: #eff6ff;
        color: #1d4ed8;
        padding: 2px 8px;
        border-radius: 9999px;
        font-size: 0.72rem;
        font-weight: 500;
    }
    .source-excerpt {
        font-size: 0.8rem;
        color: #475569;
        line-height: 1.45;
    }

    /* Empty state card */
    .empty-state {
        border: 1px dashed #cbd5e1;
        border-radius: 14px;
        padding: 2.2rem 1.5rem;
        text-align: center;
        background: #f8fafc;
        margin-top: 1rem;
    }
    .empty-title {
        font-size: 1.05rem;
        font-weight: 600;
        color: #1e293b;
        margin-bottom: 0.35rem;
    }
    .empty-desc {
        font-size: 0.88rem;
        color: #64748b;
        max-width: 480px;
        margin: 0 auto;
    }

    /* Subtle primary button */
    div.stButton > button[kind="primary"] {
        background-color: #0f172a;
        border-color: #0f172a;
        border-radius: 8px;
        font-weight: 500;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #1e293b;
        border-color: #1e293b;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_health():
    try:
        resp = requests.get(f"{BACKEND_URL}/health", timeout=3)
        if resp.status_code == 200:
            return resp.json()
    except requests.RequestException:
        return None
    return None


def get_documents():
    try:
        resp = requests.get(f"{BACKEND_URL}/documents", timeout=8)
        if resp.status_code == 200:
            return resp.json().get("documents", [])
    except requests.RequestException:
        return []
    return []


def render_sources(sources):
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})", expanded=False):
        for src in sources:
            score_pct = int(round(src["similarity_score"] * 100))
            st.markdown(
                f"""
                <div class="source-card">
                    <div class="source-header">
                        <span>{src['document_name']} &middot; Page {src['page_number']}</span>
                        <span class="source-badge">{score_pct}% match</span>
                    </div>
                    <div class="source-excerpt">{src['excerpt']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# --- Sidebar: Minimal Document Workspace ---
with st.sidebar:
    st.markdown("### Workspace")

    health = get_health()
    if health:
        chunks_count = health.get("indexed_chunks", 0)
        if health.get("gemini_api_key_configured"):
            st.markdown(
                f'<div class="status-pill status-ok"><span class="dot dot-ok"></span>Connected &middot; {chunks_count} chunks</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="status-pill status-warn"><span class="dot dot-warn"></span>API key missing in .env</div>',
                unsafe_allow_html=True,
            )
    else:
        st.markdown(
            '<div class="status-pill status-err"><span class="dot dot-err"></span>Backend offline</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            f"Start FastAPI on `{BACKEND_URL}` (or run `start_app.bat`), then refresh."
        )

    st.markdown("#### Upload Document / Data")
    uploaded_file = st.file_uploader(
        "Upload Document",
        type=["pdf", "txt", "md", "csv", "json"],
        label_visibility="collapsed",
    )
    if uploaded_file is not None:
        if st.button("Index Document", type="primary", use_container_width=True):
            if not health:
                st.error("Backend is offline. Start FastAPI first.")
            else:
                with st.spinner("Extracting, chunking & embedding..."):
                    try:
                        files = {
                            "file": (
                                uploaded_file.name,
                                uploaded_file.getvalue(),
                                uploaded_file.type or "application/octet-stream",
                            )
                        }
                        resp = requests.post(
                            f"{BACKEND_URL}/documents/upload",
                            files=files,
                            timeout=120,
                        )
                        data = resp.json()
                        if resp.status_code == 200:
                            if data.get("status") == "duplicate":
                                st.info(data.get("message", "Already indexed."))
                            else:
                                st.success(data.get("message", "Indexed!"))
                                st.rerun()
                        else:
                            st.error(data.get("detail", "Upload failed."))
                    except requests.RequestException:
                        st.error("Could not reach backend.")

    st.markdown("---")
    st.markdown("#### Documents")
    docs = get_documents() if health else []
    if not docs:
        st.caption("No documents indexed yet.")
    else:
        for doc in docs:
            col1, col2 = st.columns([5, 1])
            with col1:
                st.markdown(
                    f"""
                    <div class="doc-card">
                        <div class="doc-name" title="{doc['document_name']}">{doc['document_name']}</div>
                        <div class="doc-meta">{doc['page_count']} pages &middot; {doc['chunk_count']} chunks</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with col2:
                if st.button("✕", key=f"del_{doc['document_id']}", help="Remove document"):
                    try:
                        del_resp = requests.delete(
                            f"{BACKEND_URL}/documents/{doc['document_id']}", timeout=15
                        )
                        if del_resp.status_code == 200:
                            st.rerun()
                        else:
                            st.error("Delete failed.")
                    except requests.RequestException:
                        st.error("Connection error.")

    st.markdown("---")
    with st.expander("Retrieval Settings"):
        top_k = st.slider("Top-K Chunks", min_value=1, max_value=10, value=5)
        doc_options = {"All Documents": None}
        for doc in docs:
            doc_options[doc["document_name"]] = doc["document_id"]
        selected_label = st.selectbox("Scope", options=list(doc_options.keys()))
        selected_doc_id = doc_options[selected_label]


# --- Main Chat Area ---
st.markdown('<div class="app-title">Document Assistant</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="app-subtitle">Ask questions about your uploaded PDFs with grounded answers and page citations.</div>',
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []

if not st.session_state.messages:
    st.markdown(
        """
        <div class="empty-state">
            <div class="empty-title">Ready when you are</div>
            <div class="empty-desc">
                Upload a PDF in the sidebar, click <b>Index Document</b>, and ask any question below.
                Answers are grounded in your documents with exact page references.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        render_sources(msg.get("sources"))

question = st.chat_input("Ask anything about your documents...")

if question:
    if not health:
        st.error(
            f"Cannot connect to the FastAPI backend at `{BACKEND_URL}`. "
            "Run `start_app.bat` or start `uvicorn backend.main:app --port 8000` first."
        )
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching documents..."):
                try:
                    recent_history = [
                        {"role": m["role"], "content": m["content"]}
                        for m in st.session_state.messages[:-1][-6:]
                    ]
                    payload = {
                        "question": question,
                        "top_k": top_k,
                        "document_id": selected_doc_id,
                        "history": recent_history,
                    }
                    resp = requests.post(
                        f"{BACKEND_URL}/chat/ask",
                        json=payload,
                        timeout=60,
                    )
                    data = resp.json()
                    if resp.status_code == 200:
                        answer = data.get("answer", "")
                        sources = data.get("sources", [])
                        st.markdown(answer)
                        render_sources(sources)
                        st.session_state.messages.append(
                            {"role": "assistant", "content": answer, "sources": sources}
                        )
                    else:
                        st.error(data.get("detail", "Failed to generate an answer."))
                except requests.RequestException:
                    st.error("Lost connection to the backend. Please check if FastAPI is running.")
