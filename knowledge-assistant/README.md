# Enterprise Knowledge Assistant

Ask questions about your PDFs and get answers grounded in them, with citations that open the
original document at the right page. A small agent can also call an external API when a question
needs live data (exchange rates, public holidays).

## Where each of the six steps lives

Every step is marked in the code with a `STEP n of 6` comment explaining it in plain words.

| # | Step | Code |
|---|------|------|
| 1 | Ingest PDF documents | `app/pdf_loader.py`, `app/ingest.py`, upload endpoint in `app/main.py` |
| 2 | Chunk and embed them | `app/chunking.py`, `app/embeddings.py` |
| 3 | Store vectors in a database | `app/store.py` (Chroma for vectors, SQLite for the document list) |
| 4 | Retrieve relevant passages | `app/retrieval.py` |
| 5 | Gemini writes a grounded answer | `app/prompts.py`, `app/llm.py`, `app/agent.py` |
| 6 | Citations to the original documents | `app/citations.py`, `/api/documents/{id}/file`, `app/static/index.html` |

The agent's external API tools are in `app/tools.py` (Frankfurter exchange rates, Nager.Date holidays; both free, no key).

## Run it (offline, no key needed)

```bash
cd ~/Downloads/knowledge-assistant
.venv/bin/python scripts/make_sample_docs.py samples      # 5 fictional Acme Corp PDFs
.venv/bin/python -m app.cli ingest samples
.venv/bin/uvicorn app.main:app_factory --factory --port 8765
```

Open http://localhost:8765. Try:
- "How many weeks of paid parental leave do primary caregivers get?"
- "What is the liability cap in the Northwind agreement?"
- "Convert 200 USD to EUR" (triggers the exchange-rate API)

Without a key the app runs in **stub mode**: word-matching embeddings and an extractive "answerer".
It exercises the whole pipeline but is not a language model, so quality is far below Gemini.

## Turn on Gemini

Create `.env` in this folder:

```
GEMINI_API_KEY=your-key-from-ai-studio
# optional: GEMINI_MODEL=gemini-2.5-flash   EMBED_MODEL=gemini-embedding-001
```

Or use Vertex AI (no key; uses `gcloud auth application-default login`):

```
USE_VERTEX=true
GOOGLE_CLOUD_PROJECT=my-project
GOOGLE_CLOUD_LOCATION=us-central1
```

Vectors from different embedding models are not comparable, so each model gets its own collection.
After switching, run `.venv/bin/python -m app.cli reindex` to re-embed the stored PDFs.

## Tests

```bash
.venv/bin/python -m pytest -q
```

Covers chunking, idempotent ingest, retrieval accuracy on the samples, citation validation, the agent's
tool loop, tool input validation and host allow-list, the HTTP API, and the Gemini adapters against a fake client.
**The live Gemini calls themselves have not been run** (no key was available when this was built).

## Going to GCP / 10,000 documents

| Local | GCP |
|-------|-----|
| FastAPI process | Cloud Run |
| `data/docs` PDFs | Cloud Storage (upload triggers ingestion via Pub/Sub / Eventarc) |
| Chroma | Vertex AI Vector Search, or AlloyDB / Cloud SQL with pgvector |
| SQLite registry | Cloud SQL |
| API key | Vertex AI with a service account (`USE_VERTEX=true`) |

For 10k documents you would also want: a background ingestion queue with batch embedding, per-document
access control (store allowed groups as chunk metadata and filter at query time, so people never see
passages from documents they cannot open), OCR for scanned PDFs (Document AI), a reranker after retrieval,
hybrid keyword+vector search for exact terms like contract numbers, and authentication in front of the API.

## Known limits

- No authentication or per-user permissions (local learning build).
- Scanned PDFs are rejected, not OCR'd.
- Tables in PDFs are flattened to text.
- The sample PDFs are invented; they are not real policy or legal text.
