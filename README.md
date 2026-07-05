# KnowledgeBase Agent

An AI agent that answers questions from your company's internal documents
(PDF, DOCX, TXT, Markdown) using **local, free, and private** AI — no API
keys, no data leaving your machine.

Built with **Ollama** (local LLM + embeddings), **LangChain** (orchestration),
and **ChromaDB** (vector search).

## How it works

```
Documents (PDF/DOCX/TXT)
        │
        ▼
  Chunking (LangChain text splitter)
        │
        ▼
  Embeddings (Ollama: nomic-embed-text)
        │
        ▼
  Vector Store (ChromaDB, persisted locally)
        │
        ▼
  User Question ──► Similarity Search ──► Relevant Chunks
        │
        ▼
  LLM (Ollama: llama3.2) generates a grounded answer + cites sources
```

If no chunk is relevant enough to the question, the agent tells you it
couldn't find an answer instead of making one up.

## Prerequisites

1. **Python 3.10+**
2. **Ollama** installed locally — [download here](https://ollama.com/)

## Setup

### 1. Install Ollama and pull the required models

```bash
# Install Ollama (see https://ollama.com/ for your OS)

# Pull the embedding model (used to index documents)
ollama pull nomic-embed-text

# Pull the chat model (used to generate answers)
ollama pull llama3.2
```

Make sure Ollama is running in the background (it usually starts
automatically after install; otherwise run `ollama serve`).

### 2. Clone this repo and set up a virtual environment

```bash
git clone <your-repo-url>
cd knowledgebase-agent

python -m venv venv
source venv/bin/activate      # on Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 3. Add your company documents

Drop your `.pdf`, `.docx`, `.txt`, or `.md` files into the `data/` folder.
Two sample policy documents are already included so you can test the agent
right away without adding your own files.

### 4. Ingest the documents

This reads, chunks, and embeds all documents in `data/`, then saves them
to a local vector store:

```bash
python src/ingest.py
```

You should see output confirming each file was loaded and how many chunks
were created.

### 5. Ask questions

**Single question:**
```bash
python src/main.py ask "How many days of annual leave do employees get?"
```

**Interactive chat:**
```bash
python src/main.py chat
```

Example session:
```
You: How many sick days do I get?
============================================================
Employees receive 10 days of paid sick leave per year. A medical
certificate is required if sick leave exceeds 2 consecutive days.

Sources: it_policy.txt, leave_policy.txt
============================================================
```

## Project structure

```
knowledgebase-agent/
├── README.md
├── requirements.txt
├── .gitignore
├── data/                   # your company documents go here
│   ├── leave_policy.txt    # sample document
│   └── it_policy.txt       # sample document
├── src/
│   ├── ingest.py           # loads, chunks, embeds, and stores documents
│   ├── agent.py            # retrieval + LLM answering logic
│   └── main.py             # CLI entrypoint (ask / chat)
└── vector_store/           # generated after running ingest.py (gitignored)
```

## Configuration

All scripts accept optional flags to change models or paths:

```bash
python src/ingest.py --data-dir data --persist-dir vector_store --embedding-model nomic-embed-text
python src/main.py --llm-model llama3.2 ask "your question"
```

You can swap `llama3.2` for any other Ollama model (e.g. `mistral`, `phi3`)
as long as you `ollama pull` it first.

## Re-ingesting after adding new documents

Just re-run `python src/ingest.py`. It will re-embed and re-store the full
document set (delete the `vector_store/` folder first if you want a fully
clean rebuild).

## Notes on the similarity threshold

`agent.py` filters out retrieved chunks below a relevance threshold
(default `0.35`) so the agent doesn't force an answer from unrelated
content. If you find it's being too strict or too loose, adjust
`similarity_threshold` in `KnowledgeBaseAgent.__init__`.

## Possible extensions

- Swap the CLI for a **Streamlit** or **Gradio** web UI
- Add a **FastAPI** wrapper to expose `/ask` as an HTTP endpoint
- Support hosted LLMs (OpenAI/Anthropic) as an alternative to Ollama
- Add per-department knowledge bases (separate Chroma collections)
- Log all Q&A pairs to a database for auditing/analytics
