# RAG Book Assistant

**Ask questions in natural language over your own PDFs** — without fine-tuning. This repo is a minimal **retrieval-augmented generation (RAG)** pipeline: split the document, embed chunks locally, store them in a vector database, retrieve the most relevant passages, and let a language model answer **only from that context**.

Two interfaces, one brain: a **Streamlit** app for upload + chat, and a **CLI** for quick terminal sessions once the index exists.

---

## Why this pattern matters

Generic LLMs hallucinate or drift when you need **document-faithful** answers. RAG grounds the model by **injecting retrieved text** into the prompt, so the model “reads” your source at answer time. You trade a bit of latency for **traceability** and **control** over what the model is allowed to know.

---

## Architecture

```mermaid
flowchart LR
  PDF[PDF upload] --> Load[PyPDFLoader]
  Load --> Split[RecursiveCharacterTextSplitter]
  Split --> Emb[HuggingFace Embeddings]
  Emb --> VS[(Chroma chroma_db)]
  Q[User question] --> Ret[MMR retriever]
  VS --> Ret
  Ret --> Ctx[Context string]
  Ctx --> LLM[Mistral API]
  Q --> LLM
  LLM --> A[Answer]
```

| Stage | Choice in this project | Role |
|--------|-------------------------|------|
| Ingestion | `PyPDFLoader` | Turn PDF pages into text documents. |
| Chunking | 1000 chars, 200 overlap | Balance context size vs. precision; overlap preserves sentence boundaries across splits. |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | Fast, local vectors; same model must be used to load an existing `chroma_db`. |
| Store | Chroma + `persist_directory="chroma_db"` | On-disk index you can reload across app restarts. |
| Retrieval | **MMR** (Maximal Marginal Relevance) | Reduces redundant chunks; `fetch_k` → pool, `k` → final, `lambda_mult` → relevance vs. diversity. |
| Generation | `ChatMistralAI` (`mistral-small-2506`) | Cloud LLM; answers from retrieved context only (enforced in the system prompt). |

---

## Repository layout

This project is intentionally small — four files:

| File | Purpose |
|------|---------|
| `app.py` | Streamlit UI: PDF upload, build/load vector DB, Q&A + chat history. |
| `main.py` | Terminal loop over an **existing** `chroma_db` (exit with `0`). |
| `requirements.txt` | Pinned stack for a clean `pip install`. |
| `README.md` | You are here. |

---

## Quick start

**Prerequisites:** Python 3.10+, a [Mistral API key](https://console.mistral.ai/).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file next to the scripts:

```env
MISTRAL_API_KEY=your_key_here
```

**Never commit `.env`** or your `chroma_db/` folder.

### Web app (create index + chat)

```bash
streamlit run app.py
```

1. Upload a PDF.  
2. Click **Create Vector Database** (writes `chroma_db/`).  
3. Ask questions; history stays in the session until you clear it.

### CLI (chat only, index must exist)

```bash
python main.py
```

If `chroma_db` is missing, the script exits with a short hint to run the Streamlit flow first.

---

## Key learnings

1. **RAG is “search + prompt,” not magic.** Quality depends on chunking, embedding model, and retrieval settings as much as on the LLM.

2. **Chunk size and overlap are hyperparameters.** Too large → noisy context; too small → fragmented meaning. Overlap helps so concepts split across chunk boundaries are still recoverable.

3. **Same embeddings when reloading.** Chroma stores vectors; loading the DB requires the **same** embedding model/dimensionality, or retrieval will be meaningless.

4. **MMR vs. pure similarity.** Top-`k` similarity can return near-duplicate chunks. MMR trades a little raw relevance for **diversity**, which often yields broader, less redundant context for the LLM.

5. **Grounding is a contract in the prompt.** The system message forces answers from context only and a fallback phrase when the document does not contain the answer — that reduces confident hallucinations on missing information.

6. **`main.py` vs. `app.py` retrieval differs slightly** (`k=3` vs. `k=4`). Small changes in `k` and MMR parameters can shift which evidence the model sees; worth tuning per document type.

---

## Author
Sahil Bhatti