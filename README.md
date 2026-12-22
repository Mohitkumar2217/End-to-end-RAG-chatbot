# End-to-End PDF RAG Chatbot

A conversational Retrieval-Augmented Generation (RAG) chatbot built with **Streamlit**, **LangChain**, **ChromaDB**, **HuggingFace Embeddings**, and **Groq** LLMs. Upload one or more PDF files and ask grounded follow-up questions with streaming responses and source citations.

## Features

- **Multi-PDF upload & fast indexing** — Extracts text using `PyMuPDFLoader` (`pymupdf`), splits documents into chunks, embeds them locally with `all-MiniLM-L6-v2`, and stores them in ChromaDB. Embeddings and vector indexes are cached across reruns with `@st.cache_resource`.
- **Conversational memory** — Uses a history-aware retriever so follow-up questions work naturally within each chat session.
- **Streaming responses & step view** — Streams answers token by token via `st.write_stream`, with a collapsible thinking/retrieval step panel showing how many passages and pages were matched.
- **Source citations** — Each reply includes an expandable **Sources** section displaying the file name, page number, and text excerpt for every retrieved chunk.
- **Multiple chat sessions** — Create, switch between, and delete recent chats from the sidebar.
- **Interactive UI** — Starter suggestion chips on empty chats, per-message thumbs feedback, stop/retry support, and a dual light/dark theme configured via `.streamlit/config.toml`.
- **Model selection** — Switch between supported Groq models directly from the sidebar (`openai/gpt-oss-120b`, `llama-3.3-70b-versatile`, `llama-3.1-8b-instant`).

## Project Structure

```text
End-to-end RAG chatbot/
├── .env                                    # Environment variables (not committed)
├── pyproject.toml                          # Project metadata & dependencies (uv)
├── requirements.txt                        # Pip requirements
├── uv.lock                                 # Locked dependency versions
├── README.md
└── src/
    └── end_to_end_rag_chatbot/
        ├── .streamlit/
        │   └── config.toml                 # Dual light/dark theme & typography
        ├── app.py                          # Main Streamlit chatbot app
        ├── __init__.py
        ├── generator.py                    # Reserved for generation logic
        └── retriever.py                    # Reserved for retrieval logic
```

## Prerequisites

- **Python** `>= 3.14` (or matching `.python-version`)
- **[uv](https://docs.astral.sh/uv/)** (recommended) or `pip`
- A **Groq API key** — create one at [console.groq.com](https://console.groq.com/)
- *(Optional)* A **HuggingFace token** (`HF_TOKEN`) to avoid rate limits when downloading the embedding model

## Getting Started

### 1. Install dependencies

Using `uv`:

```powershell
uv sync
```

### 2. Configure environment variables

Create or update the `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
HF_TOKEN=your_huggingface_token_here
```

> You can also paste your Groq API key directly into the sidebar at runtime.

### 3. Run the app

From the project root:

```powershell
uv run streamlit run src/end_to_end_rag_chatbot/app.py
```

Or from `src/end_to_end_rag_chatbot`:

```powershell
uv run streamlit run app.py
```

If you prefer activating the virtual environment manually:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run src/end_to_end_rag_chatbot/app.py
```

Then open the local URL shown in your terminal (usually `http://localhost:8501`).

## How It Works

1. **Upload** — Uploaded PDFs are written to temporary files, parsed with `PyMuPDFLoader`, tagged with their original file name, and cleaned up immediately.
2. **Chunk & Embed** — Text is split with `RecursiveCharacterTextSplitter` (`chunk_size=1500`, `chunk_overlap=200`), embedded via `HuggingFaceEmbeddings("all-MiniLM-L6-v2")`, and indexed in an in-memory Chroma vectorstore.
3. **Retrieve** — A history-aware retriever reformulates follow-up questions using prior chat messages and fetches the top 4 matching chunks.
4. **Generate** — The retrieved context and conversation history are passed to `ChatGroq` via `RunnableWithMessageHistory`, streaming the answer and attaching source citations.

## Tech Stack

| Layer | Technology |
| --- | --- |
| UI & Theme | Streamlit (`>= 1.69.0`) |
| Orchestration | LangChain (`langchain`, `langchain-classic`) |
| LLM Provider | Groq (`langchain-groq`) |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` (`sentence-transformers`) |
| Vector Store | ChromaDB (`langchain-chroma`) |
| PDF Parsing | PyMuPDF (`pymupdf`) |
| Package Manager | `uv` |
