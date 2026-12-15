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
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

GROQ_MODELS = {
    "Llama 3.3 70B — best quality": "llama-3.3-70b-versatile",
    "Llama 3.1 8B — fastest": "llama-3.1-8b-instant",
    "GPT-OSS 120B — strong reasoning": "openai/gpt-oss-120b",
}

SUGGESTED_QUESTIONS = [
    "Summarize this document in simple words.",
    "What are the main key points of this document?",
    "Explain the most important topic in detail.",
]

# ----------------------------------------------------------------------------
# Custom CSS — premium dark UI with purple/teal gradient accents
# ----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    .stApp {
        background:
            radial-gradient(900px 500px at 85% -10%, rgba(139,92,246,.22), transparent 60%),
            radial-gradient(800px 450px at -10% 10%, rgba(20,184,166,.16), transparent 60%),
            #0B1120;
    }
    .block-container { padding-top: 2.2rem; max-width: 1150px; }

    /* ---------- Hero ---------- */
    .hero {
        text-align: center;
        padding: 2.4rem 1.5rem 2rem 1.5rem;
        border-radius: 24px;
        background: linear-gradient(135deg, rgba(139,92,246,.16), rgba(20,184,166,.10));
        border: 1px solid rgba(148,163,184,.22);
        box-shadow: 0 20px 50px rgba(0,0,0,.35);
        margin-bottom: 1.4rem;
    }
    .hero-badge {
        display: inline-block;
        padding: .32rem .9rem;
        border-radius: 999px;
        font-size: .78rem;
        font-weight: 700;
        letter-spacing: .06em;
        color: #C4B5FD;
        background: rgba(139,92,246,.16);
        border: 1px solid rgba(167,139,250,.45);
        margin-bottom: 1rem;
    }
    .hero h1 {
        font-size: 2.9rem;
        font-weight: 800;
        line-height: 1.12;
        margin: 0 0 .7rem 0;
        background: linear-gradient(90deg, #F8FAFC, #C4B5FD 55%, #5EEAD4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero p {
        color: #CBD5E1;
        font-size: 1.05rem;
        max-width: 720px;
        margin: 0 auto;
        line-height: 1.65;
    }

    /* ---------- Feature cards ---------- */
    .feature-card {
        height: 100%;
        padding: 1.15rem 1.2rem;
        border-radius: 18px;
        background: rgba(17,24,39,.78);
        border: 1px solid rgba(148,163,184,.20);
        transition: transform .18s ease, border-color .18s ease;
    }
    .feature-card:hover {
        transform: translateY(-3px);
        border-color: rgba(167,139,250,.65);
    }
    .feature-icon { font-size: 1.55rem; margin-bottom: .45rem; }
    .feature-card h3 { font-size: 1rem; margin: 0 0 .35rem 0; color: #F8FAFC; }
    .feature-card p { font-size: .88rem; color: #94A3B8; margin: 0; line-height: 1.55; }

    /* ---------- Sidebar ---------- */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0F172A, #111827);
        border-right: 1px solid rgba(148,163,184,.20);
    }
    .sidebar-logo {
        text-align: center;
        padding: .4rem 0 .2rem 0;
    }
    .sidebar-logo .logo-icon { font-size: 2.5rem; }
    .sidebar-logo h2 {
        margin: .15rem 0 0 0;
        font-size: 1.45rem;
        font-weight: 800;
        background: linear-gradient(90deg, #C4B5FD, #5EEAD4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .sidebar-logo p { color: #94A3B8; font-size: .82rem; margin: .2rem 0 0 0; }
    .key-note { color: #94A3B8; font-size: .8rem; line-height: 1.5; }

    /* ---------- Buttons / inputs / chat ---------- */
    .stButton > button, .stDownloadButton > button {
        border-radius: 12px;
        font-weight: 700;
        border: 1px solid rgba(167,139,250,.45);
        transition: transform .15s ease, box-shadow .15s ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 8px 22px rgba(139,92,246,.35);
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #7C3AED, #0D9488);
        border: none;
        color: #FFFFFF;
    }
    [data-testid="stFileUploaderDropzone"] {
        border-radius: 16px;
        border: 1.6px dashed rgba(167,139,250,.55);
        background: rgba(139,92,246,.06);
    }
    [data-testid="stChatMessage"] {
        border-radius: 18px;
        border: 1px solid rgba(148,163,184,.18);
        background: rgba(17,24,39,.72);
        padding: .35rem .6rem;
    }
    [data-testid="stMetric"] {
        background: rgba(17,24,39,.78);
        border: 1px solid rgba(148,163,184,.20);
        border-radius: 16px;
        padding: .9rem 1rem;
    }
    .footer {
        text-align: center;
        color: #64748B;
        font-size: .82rem;
        padding: 2rem 0 .6rem 0;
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
        <div class="sidebar-logo">
            <div class="logo-icon">🧠</div>
            <h2>DocMind AI</h2>
            <p>Chat with your PDF using RAG</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()

    st.subheader("🔐 Your Groq API Key")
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
        st.success("API key added — you are ready to ask questions.", icon="✅")
    else:
        st.warning("Add your Groq API key to start chatting.", icon="🔑")

    st.markdown(
        '<p class="key-note">Don\'t have a key? '
        '<a href="https://console.groq.com/keys" target="_blank">'
        "Get a free Groq API key →</a><br>"
        "Your key stays in your browser session only. "
        "Never share it with anyone.</p>",
        unsafe_allow_html=True,
    )

    st.divider()
    st.subheader("🤖 AI Model")
    model_label = st.selectbox(
        "Choose a Groq model",
        options=list(GROQ_MODELS.keys()),
        index=0,
        label_visibility="collapsed",
    )
    selected_model = GROQ_MODELS[model_label]
    st.caption(f"Model ID: `{selected_model}`")

    st.divider()
    with st.expander("⚙️ Advanced RAG Settings"):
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

    st.divider()
    col_clear, col_reset = st.columns(2)
    with col_clear:
        st.button("🧹 Clear chat", use_container_width=True, on_click=clear_chat)
    with col_reset:
        st.button("🔄 Reset PDF", use_container_width=True, on_click=reset_document)

    if st.session_state.messages:
        transcript = "\n\n".join(
            f"{'You' if m['role'] == 'user' else 'DocMind AI'}: {m['content']}"
            for m in st.session_state.messages
        )
        st.download_button(
            "⬇️ Download chat",
            data=transcript,
            file_name="docmind-chat.txt",
            mime="text/plain",
            use_container_width=True,
        )

    st.divider()
    with st.expander("ℹ️ How it works"):
        st.markdown(
            "1. **Upload** a PDF\n"
            "2. Text is **extracted** page by page\n"
            "3. Text is split into **chunks**\n"
            "4. Chunks are **tokenized + embedded** with an open-source model\n"
            "5. Vectors are stored in **FAISS**\n"
            "6. Your question is matched by **semantic search**\n"
            "7. **Groq LLM** answers using only the retrieved chunks"
        )

# ----------------------------------------------------------------------------
# Main area — hero + feature cards
# ----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <span class="hero-badge">OPEN-SOURCE RAG • FAISS • GROQ</span>
        <h1>Chat with any PDF 📄✨</h1>
        <p>Upload a document, and DocMind AI reads it, builds a searchable
        knowledge base with embeddings, and answers your questions with
        page references — powered by your own Groq API key.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

feature_cols = st.columns(3)
features = [
    ("📤", "1. Upload your PDF",
     "Notes, research papers, reports, books — one or multiple PDFs at once."),
    ("🧩", "2. Smart indexing",
     "Text is chunked, embedded with an open-source model, and stored in FAISS."),
    ("💬", "3. Ask anything",
     "Get fast, grounded answers from Groq models with source pages shown."),
]
for col, (icon, title, text) in zip(feature_cols, features):
    with col:
        st.markdown(
            f"""
            <div class="feature-card">
                <div class="feature-icon">{icon}</div>
                <h3>{title}</h3>
                <p>{text}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.write("")

# ----------------------------------------------------------------------------
# Upload + process
# ----------------------------------------------------------------------------
with st.container(border=True):
    st.subheader("📄 Upload your document")
    uploaded_files = st.file_uploader(
        "Drag & drop PDF file(s) here, or click to browse",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if uploaded_files:
        names = ", ".join(f"**{f.name}**" for f in uploaded_files)
        st.caption(f"Selected: {names}")

    process_clicked = st.button(
        "🚀 Process PDF & Build Knowledge Base",
        type="primary",
        use_container_width=True,
        disabled=not uploaded_files,
    )

    if process_clicked and uploaded_files:
        started = time.time()
        try:
            with st.spinner(
                "Reading PDF → creating chunks → generating embeddings → "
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
            st.success(
                f"Knowledge base ready in {time.time() - started:.1f}s — "
                f"{stats['chunks']} chunks indexed. Now ask your question below! 🎉",
                icon="✅",
            )
        except Exception as error:
            st.error(f"Could not process the PDF: {error}", icon="❌")

# ----------------------------------------------------------------------------
# Document stats
# ----------------------------------------------------------------------------
if st.session_state.doc_stats:
    stats = st.session_state.doc_stats
    st.write("")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("📚 Documents", stats["documents"])
    m2.metric("📄 Pages", stats["pages"])
    m3.metric("🧩 Chunks in FAISS", stats["chunks"])
    m4.metric("🔤 Approx. tokens", f"{stats['approx_tokens']:,}")
    st.caption(
        "Indexed: " + ", ".join(st.session_state.processed_files)
    )

# ----------------------------------------------------------------------------
# Chat
# ----------------------------------------------------------------------------
st.divider()
st.subheader("💬 Ask your document")

pending_question = None

if st.session_state.index is None:
    st.info(
        "👆 Upload a PDF and click **Process PDF** first — then you can chat "
        "with your document here.",
        icon="📄",
    )
else:
    if not api_key:
        st.warning(
            "Your document is indexed ✅ — now add your **Groq API key** in "
            "the sidebar (left side) to start asking questions.",
            icon="🔑",
        )

    # Suggested questions (only before the first message, to keep UI clean)
    if not st.session_state.messages:
        st.caption("Try one of these:")
        suggestion_cols = st.columns(len(SUGGESTED_QUESTIONS))
        for col, suggestion in zip(suggestion_cols, SUGGESTED_QUESTIONS):
            with col:
                if st.button(suggestion, use_container_width=True):
                    pending_question = suggestion

    # Previous messages
    for message in st.session_state.messages:
        avatar = "🧑" if message["role"] == "user" else "🧠"
        with st.chat_message(message["role"], avatar=avatar):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander("📚 Sources used"):
                    for source in message["sources"]:
                        st.markdown(
                            f"**{source['source']} — Page {source['page']}** "
                            f"(similarity: {source['score']:.2f})"
                        )
                        st.caption(source["text"][:500] + "...")

question = st.chat_input(
    "Ask a question about your PDF...",
    disabled=st.session_state.index is None,
)
if pending_question:
    question = pending_question

if question:
    if not api_key:
        st.error(
            "Please add your Groq API key in the sidebar first. "
            "Get a free key at https://console.groq.com/keys",
            icon="🔐",
        )
        st.stop()

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(question)

    with st.chat_message("assistant", avatar="🧠"):
        try:
            with st.spinner("Searching FAISS for relevant chunks..."):
                sources = search_chunks(question, top_k)

            answer = st.write_stream(
                stream_groq_answer(
                    api_key, selected_model, question, sources, temperature
                )
            )

            with st.expander("📚 Sources used"):
                for source in sources:
                    st.markdown(
                        f"**{source['source']} — Page {source['page']}** "
                        f"(similarity: {source['score']:.2f})"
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
                    "to the Llama 3.1 8B model in the sidebar."
                )
            else:
                friendly = f"Something went wrong: {error_text}"
            st.error(friendly, icon="❌")
            # Remove the unanswered user message so the user can retry cleanly.
            st.session_state.messages.pop()

st.markdown(
    '<div class="footer">Built with Streamlit • FAISS • FastEmbed • Groq — '
    "DocMind AI by Azhar ✨</div>",
    unsafe_allow_html=True,
)
