"""
DocMind AI — Chat with your PDF
================================
A RAG (Retrieval-Augmented Generation) application:

    PDF upload -> text extraction -> chunking -> open-source embeddings
    -> FAISS vector database -> semantic search -> Groq LLM answer

Embeddings : BAAI/bge-small-en-v1.5 (open-source, runs locally via FastEmbed)
Vector DB  : FAISS (open-source, in-memory)
LLM        : Groq API (the user enters their OWN Groq API key in the sidebar)

Run locally:
    pip install -r requirements.txt
    streamlit run app.py
"""

import io
import re
import time

import faiss
import numpy as np
import streamlit as st
from fastembed import TextEmbedding
from groq import Groq
from pypdf import PdfReader

# ----------------------------------------------------------------------------
# Page config
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="DocMind AI — Chat with your PDF",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="auto",
)

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

# NOTE (Dec 2026): Groq shut down llama-3.3-70b-versatile and
# llama-3.1-8b-instant for free/developer tiers on 16 Aug 2026.
# Their official replacements are the GPT-OSS models below.
GROQ_MODELS = {
    "GPT-OSS 120B — best quality": "openai/gpt-oss-120b",
    "GPT-OSS 20B — fastest": "openai/gpt-oss-20b",
}

SUGGESTED_QUESTIONS = [
    "Summarize this document in simple words.",
    "What are the main key points of this document?",
    "Explain the most important topic in detail.",
]

# ----------------------------------------------------------------------------
# Custom CSS — clean, professional light UI (self-contained: looks correct
# with or without .streamlit/config.toml)
# ----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root {
        --ink: #111827;
        --muted: #6B7280;
        --border: #E5E7EB;
        --accent: #4F46E5;
        --accent-dark: #4338CA;
        --accent-soft: #EEF2FF;
        --success: #047857;
        --success-soft: #ECFDF5;
        --warn: #B45309;
        --warn-soft: #FFFBEB;
    }

    html, body, [class*="css"], .stMarkdown, .stButton button,
    .stTextInput input, .stSelectbox, .stChatInput textarea {
        font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif !important;
    }

    /* ---------- Base ---------- */
    .stApp { background: #F7F8FA; color: var(--ink); }
    .block-container {
        max-width: 920px;
        padding-top: 1.4rem;
        padding-bottom: 7rem;
    }
    #MainMenu, footer { visibility: hidden; }
    [data-testid="stHeader"] { background: transparent; }
    h1, h2, h3, h4, p, li, label, .stMarkdown { color: var(--ink); }
    [data-testid="stCaptionContainer"], .stCaption { color: var(--muted) !important; }
    a { color: var(--accent) !important; text-decoration: none; font-weight: 600; }
    a:hover { text-decoration: underline; }
    hr { border-color: var(--border) !important; }

    /* ---------- Top bar ---------- */
    .topbar {
        display: flex; align-items: center; justify-content: space-between;
        gap: 1rem; margin-bottom: 1.1rem;
    }
    .brand { display: flex; align-items: center; gap: .7rem; }
    .logo-mark {
        width: 40px; height: 40px; border-radius: 11px; flex: none;
        display: flex; align-items: center; justify-content: center;
        background: linear-gradient(135deg, #4F46E5, #7C3AED);
        color: #fff; font-weight: 800; font-size: 1.15rem;
        box-shadow: 0 6px 16px rgba(79,70,229,.30);
    }
    .brand-name { font-size: 1.12rem; font-weight: 800; line-height: 1.15; }
    .brand-sub { font-size: .8rem; color: var(--muted); }
    .tech-pills { display: flex; gap: .45rem; flex-wrap: wrap; justify-content: flex-end; }
    .tech-pill {
        font-size: .72rem; font-weight: 700; letter-spacing: .04em;
        color: #4338CA; background: var(--accent-soft);
        border: 1px solid #C7D2FE; border-radius: 999px;
        padding: .28rem .7rem;
    }

    /* ---------- Hero ---------- */
    .hero {
        background: #FFFFFF;
        border: 1px solid var(--border);
        border-radius: 20px;
        padding: 2rem 2.1rem 1.8rem 2.1rem;
        box-shadow: 0 10px 30px rgba(17,24,39,.05);
        margin-bottom: 1rem;
    }
    .hero-badge {
        display: inline-block; font-size: .72rem; font-weight: 700;
        letter-spacing: .08em; color: #4338CA;
        background: var(--accent-soft); border: 1px solid #C7D2FE;
        border-radius: 999px; padding: .3rem .75rem; margin-bottom: .9rem;
    }
    .hero h1 {
        font-size: clamp(1.75rem, 4.2vw, 2.55rem);
        font-weight: 800; line-height: 1.15; letter-spacing: -.02em;
        margin: 0 0 .65rem 0; color: var(--ink);
    }
    .hero h1 .accent { color: var(--accent); }
    .hero p {
        color: #4B5563; font-size: 1rem; line-height: 1.65;
        margin: 0; max-width: 640px;
    }

    /* ---------- Steps ---------- */
    .steps {
        display: flex; gap: .6rem; flex-wrap: wrap;
        margin: 0 0 1.15rem 0;
    }
    .step {
        flex: 1 1 180px;
        display: flex; align-items: center; gap: .65rem;
        background: #FFFFFF; border: 1px solid var(--border);
        border-radius: 14px; padding: .7rem .9rem;
    }
    .step-num {
        width: 28px; height: 28px; border-radius: 50%; flex: none;
        display: flex; align-items: center; justify-content: center;
        font-size: .82rem; font-weight: 800;
        background: #F3F4F6; color: var(--muted);
        border: 1px solid var(--border);
    }
    .step.active { border-color: #A5B4FC; box-shadow: 0 0 0 3px var(--accent-soft); }
    .step.active .step-num { background: var(--accent); color: #fff; border-color: var(--accent); }
    .step.done .step-num { background: var(--success); color: #fff; border-color: var(--success); }
    .step-title { font-size: .88rem; font-weight: 700; line-height: 1.2; }
    .step-sub { font-size: .76rem; color: var(--muted); line-height: 1.3; }

    /* ---------- Cards / sections ---------- */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: #FFFFFF;
        border: 1px solid var(--border) !important;
        border-radius: 18px !important;
        box-shadow: 0 8px 24px rgba(17,24,39,.04);
        padding: .4rem .6rem;
    }
    .section-title { font-size: 1.08rem; font-weight: 800; margin: 0; }
    .section-sub { font-size: .86rem; color: var(--muted); margin: .15rem 0 0 0; }

    /* ---------- Sidebar ---------- */
    section[data-testid="stSidebar"] {
        background: #FFFFFF;
        border-right: 1px solid var(--border);
    }
    section[data-testid="stSidebar"] .block-container { padding-top: 1.3rem; }
    .side-label {
        font-size: .7rem; font-weight: 800; letter-spacing: .09em;
        color: var(--muted); text-transform: uppercase;
        margin: 1.1rem 0 .45rem 0;
    }
    .status-pill {
        display: flex; align-items: center; gap: .5rem;
        font-size: .84rem; font-weight: 600;
        border-radius: 11px; padding: .55rem .75rem; margin-top: .55rem;
    }
    .status-ok { background: var(--success-soft); color: var(--success); border: 1px solid #A7F3D0; }
    .status-wait { background: var(--warn-soft); color: var(--warn); border: 1px solid #FDE68A; }
    .status-dot { width: 8px; height: 8px; border-radius: 50%; background: currentColor; flex: none; }
    .key-note { color: var(--muted); font-size: .8rem; line-height: 1.55; margin-top: .6rem; }
    .side-footer { color: #9CA3AF; font-size: .76rem; text-align: center; margin-top: 1.2rem; }

    /* ---------- Inputs & buttons ---------- */
    [data-baseweb="input"], [data-baseweb="select"] > div {
        border-radius: 11px !important;
        border-color: #D1D5DB !important;
        background: #FFFFFF !important;
    }
    [data-baseweb="input"]:focus-within, [data-baseweb="select"] > div:focus-within {
        border-color: var(--accent) !important;
        box-shadow: 0 0 0 3px var(--accent-soft) !important;
    }
    .stButton > button, .stDownloadButton > button {
        border-radius: 11px !important;
        font-weight: 600 !important;
        font-size: .9rem !important;
        border: 1px solid #D1D5DB !important;
        background: #FFFFFF !important;
        color: var(--ink) !important;
        transition: all .15s ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        border-color: #A5B4FC !important;
        color: var(--accent-dark) !important;
        box-shadow: 0 4px 14px rgba(79,70,229,.12);
    }
    .stButton > button[kind="primary"] {
        background: var(--accent) !important;
        border-color: var(--accent) !important;
        color: #FFFFFF !important;
        font-weight: 700 !important;
        padding: .65rem 1rem !important;
    }
    .stButton > button[kind="primary"]:hover {
        background: var(--accent-dark) !important;
        color: #FFFFFF !important;
        box-shadow: 0 8px 20px rgba(79,70,229,.28);
    }
    .stButton > button:disabled {
        background: #F3F4F6 !important; color: #9CA3AF !important;
        border-color: var(--border) !important; box-shadow: none !important;
    }

    /* ---------- File uploader ---------- */
    [data-testid="stFileUploaderDropzone"] {
        border-radius: 15px !important;
        border: 1.6px dashed #A5B4FC !important;
        background: #F5F7FF !important;
        padding: 1.1rem !important;
    }
    [data-testid="stFileUploaderDropzone"]:hover { background: var(--accent-soft) !important; }
    .file-chip {
        display: inline-block; font-size: .8rem; font-weight: 600;
        background: var(--accent-soft); color: #3730A3;
        border: 1px solid #C7D2FE; border-radius: 999px;
        padding: .3rem .75rem; margin: .15rem .3rem .15rem 0;
    }

    /* ---------- Stats ---------- */
    .stats { display: flex; gap: .6rem; flex-wrap: wrap; margin: .9rem 0 .2rem 0; }
    .stat {
        flex: 1 1 130px; background: #FFFFFF;
        border: 1px solid var(--border); border-radius: 14px;
        padding: .75rem .95rem;
    }
    .stat-value { font-size: 1.3rem; font-weight: 800; line-height: 1.15; }
    .stat-label { font-size: .74rem; font-weight: 700; letter-spacing: .05em;
                  color: var(--muted); text-transform: uppercase; }

    /* ---------- Chat ---------- */
    [data-testid="stChatMessage"] {
        background: #FFFFFF;
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: .55rem .8rem;
        box-shadow: 0 4px 14px rgba(17,24,39,.03);
    }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        background: var(--accent-soft);
        border-color: #C7D2FE;
    }
    [data-testid="stChatMessageAvatarAssistant"] { background: var(--accent) !important; color: #fff !important; }
    [data-testid="stChatMessageAvatarUser"] { background: #111827 !important; color: #fff !important; }
    [data-testid="stBottomBlockContainer"] {
        background: linear-gradient(180deg, rgba(247,248,250,0), #F7F8FA 35%) !important;
    }
    [data-testid="stChatInput"] {
        border-radius: 15px !important;
        border: 1px solid #D1D5DB !important;
        background: #FFFFFF !important;
        box-shadow: 0 10px 28px rgba(17,24,39,.10) !important;
    }
    [data-testid="stChatInput"]:focus-within {
        border-color: var(--accent) !important;
        box-shadow: 0 0 0 3px var(--accent-soft), 0 10px 28px rgba(17,24,39,.10) !important;
    }

    /* ---------- Empty state / misc ---------- */
    .empty-state { text-align: center; padding: 1.6rem 1rem 1.3rem 1rem; }
    .empty-icon {
        width: 56px; height: 56px; border-radius: 16px; margin: 0 auto .8rem auto;
        display: flex; align-items: center; justify-content: center;
        background: var(--accent-soft); color: var(--accent);
        font-size: 1.6rem; font-weight: 800;
    }
    .empty-state h3 { margin: 0 0 .35rem 0; font-size: 1.02rem; }
    .empty-state p { color: var(--muted); font-size: .9rem; margin: 0 auto; max-width: 440px; line-height: 1.6; }
    [data-testid="stExpander"] {
        background: #FFFFFF; border: 1px solid var(--border) !important;
        border-radius: 13px !important;
    }
    [data-testid="stAlert"] { border-radius: 13px !important; }
    .footer { text-align: center; color: #9CA3AF; font-size: .8rem; padding: 1.8rem 0 .4rem 0; }

    @media (max-width: 640px) {
        .block-container { padding-left: 1rem; padding-right: 1rem; padding-top: 1rem; }
        .hero { padding: 1.4rem 1.2rem; }
        .tech-pills { display: none; }
        .step { flex: 1 1 100%; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Session state
# ----------------------------------------------------------------------------
DEFAULTS = {
    "index": None,          # FAISS index
    "chunks": [],           # [{text, source, page}]
    "doc_stats": None,      # {documents, pages, chunks, approx_tokens}
    "messages": [],         # [{role, content, sources?}]
    "processed_files": [],  # names of processed PDFs
}
for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)


def clear_chat() -> None:
    st.session_state.messages = []


def reset_document() -> None:
    st.session_state.index = None
    st.session_state.chunks = []
    st.session_state.doc_stats = None
    st.session_state.messages = []
    st.session_state.processed_files = []


# ----------------------------------------------------------------------------
# RAG backend
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_embedder() -> TextEmbedding:
    """Load the open-source embedding model once (cached across reruns)."""
    return TextEmbedding(model_name=EMBEDDING_MODEL)


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pdf_pages(uploaded_file) -> tuple[list[dict], int]:
    """Return ([{text, source, page}], total_pages) for pages that have text."""
    reader = PdfReader(io.BytesIO(uploaded_file.getvalue()))
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = clean_text(page.extract_text() or "")
        if text:
            pages.append(
                {"text": text, "source": uploaded_file.name, "page": page_number}
            )
    return pages, len(reader.pages)


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Split text into overlapping chunks.
    Tries to break at a paragraph / sentence / word boundary near the limit
    so chunks never cut a word in half.
    """
    chunks: list[str] = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)

        if end < text_length:
            # Prefer a clean break point in the last 40% of the window.
            window_start = start + int(chunk_size * 0.6)
            break_at = -1
            for separator in ("\n\n", ". ", "\n", " "):
                pos = text.rfind(separator, window_start, end)
                if pos > break_at:
                    break_at = pos + len(separator)
                    break
            if break_at > start:
                end = break_at

        chunk = text[start:end].strip()
        if len(chunk) >= 40:  # skip tiny fragments
            chunks.append(chunk)

        if end >= text_length:
            break
        # Move forward, keeping `overlap` characters of context.
        start = max(end - overlap, start + 1)

    return chunks


def build_vector_store(uploaded_files, chunk_size: int, overlap: int):
    """Extract -> chunk -> embed (tokenized inside the model) -> FAISS index."""
    all_chunks: list[dict] = []
    total_pages = 0

    for uploaded_file in uploaded_files:
        pages, page_count = extract_pdf_pages(uploaded_file)
        total_pages += page_count
        for page in pages:
            for piece in chunk_text(page["text"], chunk_size, overlap):
                all_chunks.append(
                    {"text": piece, "source": page["source"], "page": page["page"]}
                )

    if not all_chunks:
        raise ValueError(
            "No readable text was found in the PDF. "
            "It may be a scanned/image-only PDF — please upload a text-based PDF."
        )

    embedder = load_embedder()
    vectors = np.array(
        list(embedder.embed([c["text"] for c in all_chunks])), dtype="float32"
    )
    # Normalize so inner product == cosine similarity.
    faiss.normalize_L2(vectors)

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    approx_tokens = sum(len(c["text"]) for c in all_chunks) // 4
    stats = {
        "documents": len(uploaded_files),
        "pages": total_pages,
        "chunks": len(all_chunks),
        "approx_tokens": approx_tokens,
    }
    return index, all_chunks, stats


def search_chunks(question: str, top_k: int) -> list[dict]:
    """Embed the question and return the most similar chunks from FAISS."""
    embedder = load_embedder()
    # query_embed adds the retrieval instruction BGE models expect.
    if hasattr(embedder, "query_embed"):
        query_vector = np.array(list(embedder.query_embed([question])), dtype="float32")
    else:
        query_vector = np.array(list(embedder.embed([question])), dtype="float32")
    faiss.normalize_L2(query_vector)

    k = min(top_k, len(st.session_state.chunks))
    scores, indices = st.session_state.index.search(query_vector, k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        chunk = dict(st.session_state.chunks[idx])
        chunk["score"] = float(score)
        results.append(chunk)
    return results


def stream_groq_answer(api_key: str, model: str, question: str,
                       sources: list[dict], temperature: float):
    """Yield the Groq LLM answer token-by-token (streaming)."""
    context = "\n\n".join(
        f"[Source {i} | {s['source']} | Page {s['page']}]\n{s['text']}"
        for i, s in enumerate(sources, start=1)
    )

    system_prompt = (
        "You are DocMind AI, a helpful assistant that answers questions about "
        "the user's uploaded PDF document.\n"
        "Rules:\n"
        "1. Answer ONLY from the provided context. Never invent facts.\n"
        "2. If the answer is not in the context, say clearly: "
        "'I could not find this information in the uploaded document.'\n"
        "3. Mention the page number naturally, e.g. (Page 4), when you use a fact.\n"
        "4. Reply in the same language as the user's question "
        "(English, Urdu, or Roman Urdu).\n"
        "5. Be clear and well-structured. Use short paragraphs or bullet points "
        "when it helps."
    )

    # Keep a little conversation memory (last 6 messages).
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[-6:]
    ]

    client = Groq(api_key=api_key)
    stream = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            *history,
            {
                "role": "user",
                "content": f"Context from the document:\n\n{context}\n\n"
                           f"Question: {question}",
            },
        ],
        temperature=temperature,
        max_tokens=1024,
        stream=True,
    )
    for part in stream:
        delta = part.choices[0].delta.content
        if delta:
            yield delta


def get_secret_api_key() -> str:
    """Optional fallback: GROQ_API_KEY from Streamlit secrets (never required)."""
    try:
        return st.secrets.get("GROQ_API_KEY", "") or ""
    except Exception:
        return ""


# ----------------------------------------------------------------------------
# Sidebar — API key, model, settings
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="brand">
            <div class="logo-mark">D</div>
            <div>
                <div class="brand-name">DocMind AI</div>
                <div class="brand-sub">PDF Q&amp;A with RAG</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="side-label">Step 1 · Your Groq API key</div>',
                unsafe_allow_html=True)
    user_api_key = st.text_input(
        "Groq API Key",
        type="password",
        placeholder="gsk_...",
        help="Paste your own Groq API key. It is used only in this session "
             "and is never saved or shared.",
        label_visibility="collapsed",
    ).strip()

    api_key = user_api_key or get_secret_api_key()

    if api_key:
        st.markdown(
            '<div class="status-pill status-ok"><span class="status-dot"></span>'
            "API key added — ready to chat</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="status-pill status-wait"><span class="status-dot"></span>'
            "Add your API key to start</div>",
            unsafe_allow_html=True,
        )

    st.markdown(
        '<p class="key-note">No key yet? '
        '<a href="https://console.groq.com/keys" target="_blank">'
        "Get a free Groq API key</a>.<br>"
        "Your key stays in your browser session only and is never saved.</p>",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="side-label">AI model</div>', unsafe_allow_html=True)
    model_label = st.selectbox(
        "Choose a Groq model",
        options=list(GROQ_MODELS.keys()),
        index=0,
        label_visibility="collapsed",
    )
    selected_model = GROQ_MODELS[model_label]
    st.caption(f"Model ID: `{selected_model}`")

    st.markdown('<div class="side-label">Settings</div>', unsafe_allow_html=True)
    with st.expander(":material/tune: Advanced RAG settings"):
        chunk_size = st.slider(
            "Chunk size (characters)", 400, 1500, 900, step=100,
            help="Smaller chunks = more precise answers. Larger = more context.",
        )
        chunk_overlap = st.slider(
            "Chunk overlap (characters)", 0, 300, 150, step=25,
            help="Overlap keeps sentences from being cut between chunks.",
        )
        top_k = st.slider(
            "Chunks to retrieve (Top-K)", 2, 8, 4,
            help="How many relevant chunks are sent to the LLM per question.",
        )
        temperature = st.slider(
            "Temperature", 0.0, 1.0, 0.2, step=0.1,
            help="Low = factual and focused. High = more creative.",
        )
        st.caption(
            f"Embeddings: `{EMBEDDING_MODEL}` (open-source)  \n"
            "Vector DB: `FAISS` (open-source)"
        )

    col_clear, col_reset = st.columns(2)
    with col_clear:
        st.button(":material/delete_sweep: Clear chat",
                  use_container_width=True, on_click=clear_chat)
    with col_reset:
        st.button(":material/restart_alt: Reset PDF",
                  use_container_width=True, on_click=reset_document)

    if st.session_state.messages:
        transcript = "\n\n".join(
            f"{'You' if m['role'] == 'user' else 'DocMind AI'}: {m['content']}"
            for m in st.session_state.messages
        )
        st.download_button(
            ":material/download: Download chat",
            data=transcript,
            file_name="docmind-chat.txt",
            mime="text/plain",
            use_container_width=True,
        )

    with st.expander(":material/info: How it works"):
        st.markdown(
            "1. **Upload** a PDF\n"
            "2. Text is **extracted** page by page\n"
            "3. Text is split into **chunks**\n"
            "4. Chunks are **tokenized + embedded** with an open-source model\n"
            "5. Vectors are stored in **FAISS**\n"
            "6. Your question is matched by **semantic search**\n"
            "7. **Groq LLM** answers using only the retrieved chunks"
        )

    st.markdown('<div class="side-footer">Built by Azhar Mehmood</div>',
                unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Main area — top bar, hero, steps
# ----------------------------------------------------------------------------
st.markdown(
    """
    <div class="topbar">
        <div class="brand">
            <div class="logo-mark">D</div>
            <div>
                <div class="brand-name">DocMind AI</div>
                <div class="brand-sub">Chat with your documents</div>
            </div>
        </div>
        <div class="tech-pills">
            <span class="tech-pill">RAG</span>
            <span class="tech-pill">FAISS</span>
            <span class="tech-pill">GROQ</span>
            <span class="tech-pill">OPEN-SOURCE EMBEDDINGS</span>
        </div>
    </div>
    <div class="hero">
        <span class="hero-badge">RETRIEVAL-AUGMENTED GENERATION</span>
        <h1>Ask questions.<br>Get answers&nbsp;<span class="accent">from your PDF.</span></h1>
        <p>Upload a document and DocMind AI builds a searchable knowledge base
        from it, then answers your questions using only its content — with the
        exact page references shown for every answer.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


def step_html(number: int, title: str, subtitle: str, state: str) -> str:
    """state: 'done' | 'active' | '' (pending)"""
    symbol = "✓" if state == "done" else str(number)
    return (
        f'<div class="step {state}"><div class="step-num">{symbol}</div>'
        f'<div><div class="step-title">{title}</div>'
        f'<div class="step-sub">{subtitle}</div></div></div>'
    )


has_key = bool(api_key)
has_doc = st.session_state.index is not None
steps = [
    step_html(1, "Add API key", "Your own Groq key, in the sidebar",
              "done" if has_key else "active"),
    step_html(2, "Upload & process PDF", "Chunking, embeddings, FAISS index",
              "done" if has_doc else ("active" if has_key else "")),
    step_html(3, "Ask questions", "Answers with source pages",
              "active" if has_doc else ""),
]
st.markdown(f'<div class="steps">{"".join(steps)}</div>', unsafe_allow_html=True)

if st.session_state.get("flash_success"):
    st.success(st.session_state.pop("flash_success"),
               icon=":material/check_circle:")

# ----------------------------------------------------------------------------
# Upload + process
# ----------------------------------------------------------------------------
with st.container(border=True):
    st.markdown(
        '<p class="section-title">Upload your document</p>'
        '<p class="section-sub">Text-based PDFs · you can add multiple files at once</p>',
        unsafe_allow_html=True,
    )
    st.write("")
    uploaded_files = st.file_uploader(
        "Drag & drop PDF file(s) here, or click to browse",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if uploaded_files:
        chips = "".join(
            f'<span class="file-chip">{f.name.replace("<", "&lt;")}</span>' for f in uploaded_files
        )
        st.markdown(chips, unsafe_allow_html=True)

    process_clicked = st.button(
        ":material/auto_awesome: Process PDF & build knowledge base",
        type="primary",
        use_container_width=True,
        disabled=not uploaded_files,
    )

    if process_clicked and uploaded_files:
        started = time.time()
        try:
            with st.spinner(
                "Reading PDF, creating chunks, generating embeddings, "
                "storing vectors in FAISS..."
            ):
                index, chunks, stats = build_vector_store(
                    uploaded_files, chunk_size, chunk_overlap
                )
            st.session_state.index = index
            st.session_state.chunks = chunks
            st.session_state.doc_stats = stats
            st.session_state.processed_files = [f.name for f in uploaded_files]
            st.session_state.messages = []
            st.session_state["flash_success"] = (
                f"Knowledge base ready in {time.time() - started:.1f}s — "
                f"{stats['chunks']} chunks indexed. Ask your first question below."
            )
            st.rerun()
        except Exception as error:
            st.error(f"Could not process the PDF: {error}",
                     icon=":material/error:")

# ----------------------------------------------------------------------------
# Document stats
# ----------------------------------------------------------------------------
if st.session_state.doc_stats:
    stats = st.session_state.doc_stats
    st.markdown(
        f"""
        <div class="stats">
            <div class="stat"><div class="stat-value">{stats['documents']}</div>
                <div class="stat-label">Documents</div></div>
            <div class="stat"><div class="stat-value">{stats['pages']}</div>
                <div class="stat-label">Pages</div></div>
            <div class="stat"><div class="stat-value">{stats['chunks']}</div>
                <div class="stat-label">Chunks in FAISS</div></div>
            <div class="stat"><div class="stat-value">{stats['approx_tokens']:,}</div>
                <div class="stat-label">Approx. tokens</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("Indexed: " + ", ".join(st.session_state.processed_files))

# ----------------------------------------------------------------------------
# Chat
# ----------------------------------------------------------------------------
st.write("")
st.markdown(
    '<p class="section-title">Chat</p>'
    '<p class="section-sub">Answers come only from your document, with sources.</p>',
    unsafe_allow_html=True,
)
st.write("")

pending_question = None

if st.session_state.index is None:
    with st.container(border=True):
        st.markdown(
            """
            <div class="empty-state">
                <div class="empty-icon">?</div>
                <h3>No document yet</h3>
                <p>Add your Groq API key in the sidebar, upload a PDF above and
                click <b>Process PDF</b>. Your chat will start here.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
else:
    if not api_key:
        st.warning(
            "Your document is indexed. Add your **Groq API key** in the "
            "sidebar to start asking questions.",
            icon=":material/key:",
        )

    if not st.session_state.messages:
        st.caption("Suggested questions")
        suggestion_cols = st.columns(len(SUGGESTED_QUESTIONS))
        for col, suggestion in zip(suggestion_cols, SUGGESTED_QUESTIONS):
            with col:
                if st.button(suggestion, use_container_width=True):
                    pending_question = suggestion

    for message in st.session_state.messages:
        avatar = ":material/person:" if message["role"] == "user" \
            else ":material/smart_toy:"
        with st.chat_message(message["role"], avatar=avatar):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander(
                    f":material/menu_book: Sources ({len(message['sources'])})"
                ):
                    for source in message["sources"]:
                        st.markdown(
                            f"**{source['source']} — Page {source['page']}** "
                            f"· similarity {source['score']:.2f}"
                        )
                        st.caption(source["text"][:500] + "...")

if st.session_state.index is None:
    chat_placeholder = "Upload and process a PDF to start chatting..."
elif not api_key:
    chat_placeholder = "Add your Groq API key in the sidebar first..."
else:
    chat_placeholder = "Ask a question about your PDF..."

question = st.chat_input(
    chat_placeholder,
    disabled=st.session_state.index is None,
)
if pending_question:
    question = pending_question

if question:
    if not api_key:
        st.error(
            "Please add your Groq API key in the sidebar first. "
            "Get a free key at https://console.groq.com/keys",
            icon=":material/key:",
        )
        st.stop()

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(question)

    with st.chat_message("assistant", avatar=":material/smart_toy:"):
        try:
            with st.spinner("Searching FAISS for relevant chunks..."):
                sources = search_chunks(question, top_k)

            answer = st.write_stream(
                stream_groq_answer(
                    api_key, selected_model, question, sources, temperature
                )
            )

            with st.expander(f":material/menu_book: Sources ({len(sources)})"):
                for source in sources:
                    st.markdown(
                        f"**{source['source']} — Page {source['page']}** "
                        f"· similarity {source['score']:.2f}"
                    )
                    st.caption(source["text"][:500] + "...")

            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )
        except Exception as error:
            error_text = str(error)
            if "401" in error_text or "invalid" in error_text.lower():
                friendly = (
                    "Your Groq API key looks invalid. Please check the key in "
                    "the sidebar and try again."
                )
            elif "429" in error_text or "rate" in error_text.lower():
                friendly = (
                    "Groq rate limit reached. Please wait a moment, or switch "
                    "to the GPT-OSS 20B model in the sidebar."
                )
            else:
                friendly = f"Something went wrong: {error_text}"
            st.error(friendly, icon=":material/error:")
            # Remove the unanswered user message so the user can retry cleanly.
            st.session_state.messages.pop()

st.markdown(
    '<div class="footer">DocMind AI · Built with Streamlit, FAISS, '
    "FastEmbed and Groq · by Azhar Mehmood</div>",
    unsafe_allow_html=True,
)
