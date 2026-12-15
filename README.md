# 🧠 DocMind AI — Chat with your PDF

A **RAG (Retrieval-Augmented Generation)** web application. Upload a PDF and ask
questions about it — answers come only from your document, with page references.

## How it works

```
PDF upload
   → text extraction (pypdf, page by page)
   → chunking (with overlap)
   → tokenization + embeddings (BAAI/bge-small-en-v1.5, open-source, via FastEmbed)
   → vector storage (FAISS, open-source)
   → semantic search (cosine similarity)
   → answer generation (Groq LLM, streaming)
```

## Features

- 📄 Upload one or multiple PDFs
- 🔐 **Bring your own Groq API key** — entered in the sidebar, used only for
  your session, never saved
- 🤖 Choose your Groq model (Llama 3.3 70B, Llama 3.1 8B, GPT-OSS 120B)
- ⚙️ Adjustable chunk size, overlap, Top-K retrieval, and temperature
- 📚 Source chunks with file name, page number, and similarity score
- 💬 Streaming chat answers with conversation memory
- ⬇️ Download your chat transcript

## Tech stack

| Layer | Technology |
|---|---|
| Frontend | Streamlit |
| Embeddings | FastEmbed — `BAAI/bge-small-en-v1.5` (open-source) |
| Vector database | FAISS (open-source) |
| LLM | Groq API (user's own key) |
| PDF parsing | pypdf |

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open the URL Streamlit shows (usually http://localhost:8501), paste your
Groq API key in the sidebar, upload a PDF, and ask questions.

Get a free Groq API key: https://console.groq.com/keys

## Deploy on Streamlit Community Cloud

1. Push `app.py` and `requirements.txt` to a GitHub repository.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **Create app** → select your repository, branch `main`, and
   main file path `app.py`.
4. Click **Deploy**. No secrets are required — every user enters their own
   Groq API key in the sidebar.

> ⚠️ Never commit your Groq API key to GitHub. This app is designed so the
> key only lives in the user's browser session.

## Project structure

```
rag-pdf-chatbot/
├── app.py                  # Complete Streamlit + RAG application
├── requirements.txt        # Python dependencies
├── README.md
└── .streamlit/
    └── config.toml         # Dark theme (optional but recommended)
```

---

Built by **Azhar Mehmood** — Web Developer | Vibe Coding | WordPress
