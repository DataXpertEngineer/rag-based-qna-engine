# RAG Based Q&A Engine

## About the project

A small RAG (retrieval-augmented generation) app that answers questions from your PDFs. You put PDFs in a folder; the app chunks them, embeds the chunks with a sentence-transformers model, and stores them in a FAISS index. You then ask questions in a loop: the app retrieves relevant chunks and uses an LLM (OpenAI or Ollama) to answer from that context only. The prompt is generic so it works for any topic.

---

## Setup & run

### Option A: uv (recommended)

[uv](https://docs.astral.sh/uv/) manages the virtualenv and dependencies from `pyproject.toml`.

```bash
# Install uv (macOS/Linux)
curl -LsSf https://astral.sh/uv/install.sh | sh

# From project root: create venv and install dependencies
uv sync
```

To add or update dependencies, edit `pyproject.toml` and run `uv sync` again. Lockfile: `uv.lock`.

### Option B: pip + venv

Dependencies are listed in `requirements.txt`. From project root:

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Put one or more PDFs in `data/`. Optional: copy `.env.example` to `.env` and set `TEAMIFIED_OPENAI_API_KEY` for OpenAI, or leave unset to use Ollama.

### Run the app

From project root, use either option:

**Option 1 — with uv** (no need to activate the venv):

```bash
uv run python src/run.py
```

**Option 2 — with pip/venv** (activate your venv first):

```bash
python src/run.py
```

At the prompt, type a question and press Enter. Type `exit` to quit.

---

## Notes on LLM choice

### OpenAI

- Set `TEAMIFIED_OPENAI_API_KEY` in `.env` (or as an environment variable).
- The app uses `OPENAI_MODEL` (default: `gpt-3.5-turbo`).
- This option provides strong reasoning quality and requires no local model setup.

### Ollama (local)

- If `TEAMIFIED_OPENAI_API_KEY` is not set, the app automatically falls back to Ollama.
- The default model is **Llama 3.2** (`OLLAMA_MODEL=llama3.2`).
- Install [Ollama](https://ollama.com), start it (`ollama serve`), pull a model (e.g. `ollama run llama3.2`), and run the app. Configure `OLLAMA_BASE_URL` and `OLLAMA_MODEL` in `.env` if needed.

#### Why Llama 3.2 as default?

- **Strong reasoning for an open-source model** – Performs well on question-answering and contextual understanding tasks common in RAG systems.
- **Good balance of quality vs. size** – Provides near GPT-class responses without requiring large GPU resources.
- **Runs on typical developer machines** – Works well on CPU-only setups via Ollama.
- **Instruction-following tuned** – Handles structured prompts (context + question) reliably.
- **Stable for long-form responses** – Produces coherent historical explanations and summaries.
- **Low operational overhead** – No API costs, no external dependencies once installed.
- **Well-supported ecosystem** – Strong community adoption and continuous improvements.

For local RAG applications, Llama 3.2 offers one of the best trade-offs between:

- **Performance**
- **Response quality**
- **Hardware efficiency**

---

## Project structure

```
rag-based-qna-engine/
├── data/
│   └── *.pdf                 # PDF sources
├── src/
│   ├── run.py                # CLI entry point
│   ├── config.py             # Settings (env / .env)
│   ├── loader.py              # Load and chunk PDFs
│   ├── embeddings.py          # Sentence-transformers embeddings
│   ├── vectorstore.py         # FAISS index build / load
│   ├── prompt.py              # RAG QA prompt template
│   ├── llm.py                 # OpenAI or Ollama chat model
│   └── qa_chain.py            # ConversationalRetrievalChain
├── tests/
├── pyproject.toml
├── requirements.txt
├── .env                       # Optional: TEAMIFIED_OPENAI_API_KEY, DATA_PATH, etc.
└── README.md
```

---

## Config (`.env` or env vars)

| Variable                   | Default                          | Description              |
|----------------------------|----------------------------------|--------------------------|
| DATA_PATH                  | data                             | Folder (or file) of PDFs |
| FAISS_PATH                 | faiss_index                      | Where to save FAISS index|
| CHUNK_SIZE                 | 800                              | Chunk size (chars)       |
| CHUNK_OVERLAP              | 150                              | Overlap between chunks   |
| EMBEDDING_MODEL            | sentence-transformers/all-MiniLM-L6-v2 | Embedding model   |
| SHOW_EMBEDDING_PROGRESS    | true                             | Show progress bar when encoding chunks |
| TOP_K                      | 4                                | Number of docs to retrieve |
| TEAMIFIED_OPENAI_API_KEY   | —                                | If set, use OpenAI       |
| OPENAI_MODEL               | gpt-3.5-turbo                    | OpenAI model             |
| OLLAMA_BASE_URL             | http://localhost:11434           | Ollama API URL           |
| OLLAMA_MODEL                | llama3.2                         | Ollama model             |

---

## Tests and coverage

```bash
uv run pytest tests/ -v --cov=src --cov-report=term-missing
```

Or with pip/venv:

```bash
pytest tests/ -v --cov=src --cov-report=term-missing
```

Coverage is reported for the `src/` package (excluding the CLI entry `run.py`).  
**Note:** Since this is a sample project, so the test suite is kept **minimal** on purpose. Coverage can be increased later (e.g. more loader/vectorstore edge cases, run.py flow, or integration tests with real PDFs).
