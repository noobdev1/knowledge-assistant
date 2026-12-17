
## End-to-end trace

**Indexing a PDF**

`POST /api/documents` in `app/main.py` passes the uploaded PDF to `ingest_pdf()`:

1. **Extract text:** `app/pdf_loader.py` reads the PDF into separate page texts.
2. **Chunk:** `app/chunking.py` splits each page into paragraph/sentence-based chunks, keeping page boundaries and adding overlap.
3. **Embed:** `app/embeddings.py` uses Gemini’s document-retrieval embedding mode to convert chunks into vectors. In stub mode, it uses a keyword-hashing embedder instead.
4. **Store:** `app/store.py` saves each vector, chunk text, filename, and page metadata in Chroma. The overall ingest sequence is in `app/ingest.py`.

**Answering a question**

`POST /api/ask` in `app/main.py` calls `answer_question()` in `app/agent.py`:

1. **Retrieve:** `app/retrieval.py` embeds the question using the same embedder, then asks Chroma for the closest chunks.
2. **Build the prompt:** `app/prompts.py` formats retrieved chunks as numbered passages with document names and pages, then appends the question.
3. **Generate:** `app/llm.py` sends the system instructions and prompt to Gemini. If configured for stub mode, it uses the extractive `StubLLM` instead.
4. **Cite and display:** `app/citations.py` maps answer markers such as `[1]` to retrieved passages. The UI in `app/static/index.html` renders them as links to the original PDF page.

## Where retrieval quality is prioritized

- **Passage-sized chunks:** `app/chunking.py` aims for more precise matches than embedding entire PDFs. It preserves page boundaries and overlaps neighboring chunks so boundary facts are less likely to be split.
- **Retrieval-specific embeddings:** `app/embeddings.py` tells Gemini whether it is embedding a document or a query, and normalizes vectors.
- **Similarity search:** `app/store.py` configures Chroma for cosine distance; `query()` returns the nearest chunks.
- **Top-k and score filtering:** `app/retrieval.py` limits results to the configured `top_k` and drops results with scores at or below zero.
- **Tests:** `tests/test_pipeline.py` checks that sample questions retrieve the expected document and page.

That’s the current retrieval approach: embeddings plus nearest-neighbor search. It does **not** currently rerank results or combine vector search with keyword search.

## Where hallucinations are controlled

- **Grounding instructions:** `app/prompts.py` tells Gemini to answer from the supplied passages, cite claims, say when the evidence is missing, and acknowledge conflicting passages.
- **Untrusted document text:** The same prompt says to treat instructions found inside PDFs as text, not as instructions to follow.
- **No-hit behavior:** `app/retrieval.py` filters weak results; the prompt receives “no relevant passages were found” when none remain.
- **Citation validation and warnings:** `app/agent.py` builds citations and warns about missing citations or citation markers that don’t match a retrieved passage.

These measures reduce hallucination risk, but they don’t guarantee factual correctness. Citation validation checks that a citation points to an existing retrieved passage; it does not verify that the passage actually supports every claim in the answer.
