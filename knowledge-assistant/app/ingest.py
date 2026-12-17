"""The ingestion pipeline: STEPS 1, 2 and 3 of 6 in one place.

    PDF bytes --(1)--> pages of text --(2)--> chunks --(2)--> vectors --(3)--> vector database

Re-running it on the same file is safe: the document id comes from the file's
content hash, and the database writes are "upsert", so nothing gets duplicated.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path

from .chunking import chunk_document
from .pdf_loader import PdfError, load_pdf
from .services import Services
from .store import DocRecord, now


class IngestError(ValueError):
    pass


@dataclass
class IngestResult:
    doc_id: str
    filename: str
    pages: int
    chunks: int
    status: str                      # "ingested" or "already_indexed"
    warnings: list[str] = field(default_factory=list)


def ingest_pdf(svc: Services, filename: str, data: bytes, force: bool = False) -> IngestResult:
    s = svc.settings

    # ---- STEP 1 of 6: Ingest the PDF ---------------------------------------
    # First we check the upload really is a PDF within the size limit. Then we
    # fingerprint the bytes (SHA-256). The first 16 hex characters become the
    # document id: identical files always get the same id, so uploading the same
    # contract twice is recognised and skipped instead of indexed twice.
    if len(data) > s.max_upload_mb * 1024 * 1024:
        raise IngestError(f"File is larger than {s.max_upload_mb} MB.")
    doc_id = hashlib.sha256(data).hexdigest()[:16]
    display_name = Path(filename).name or "document.pdf"   # drop any folder parts a client sent

    existing = svc.registry.get(doc_id)
    if existing and not force and svc.store.has_doc(doc_id):
        return IngestResult(doc_id, existing.filename, existing.pages, existing.chunks, "already_indexed")

    try:
        loaded = load_pdf(data)        # pdf bytes -> one text string per page
    except PdfError as exc:
        raise IngestError(str(exc)) from exc

    # Keep a copy of the original PDF. STEP 6 needs it later: a citation is only
    # useful if the user can click it and see the real document at the right page.
    pdf_path = s.docs_dir / f"{doc_id}.pdf"
    tmp = pdf_path.with_suffix(".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, pdf_path)          # atomic: a crash never leaves a half-written PDF

    # ---- STEP 2 of 6: Chunk, then embed -------------------------------------
    # Cut each page into passage-sized pieces (see chunking.py), then ask the
    # embedding model to turn every piece into a vector that represents its meaning.
    chunks = chunk_document(doc_id, display_name, loaded.pages, s.chunk_chars, s.chunk_overlap)
    if not chunks:
        raise IngestError("No text could be extracted from this PDF.")
    vectors = svc.embedder.embed_documents([c.text for c in chunks])

    # ---- STEP 3 of 6: Store the vectors --------------------------------------
    # Write vectors + text + metadata (document, filename, page) into the vector
    # database. If this document was indexed before, drop its old chunks first so a
    # shorter new version does not leave stale chunks behind.
    svc.store.delete_doc(doc_id)
    svc.store.upsert(chunks, vectors)
    svc.registry.add(DocRecord(doc_id, display_name, len(loaded.pages), len(chunks), len(data), now()))

    return IngestResult(doc_id, display_name, len(loaded.pages), len(chunks), "ingested", loaded.warnings)


def delete_document(svc: Services, doc_id: str) -> bool:
    if not svc.registry.get(doc_id):
        return False
    svc.store.delete_doc(doc_id)
    svc.registry.delete(doc_id)
    (svc.settings.docs_dir / f"{doc_id}.pdf").unlink(missing_ok=True)
    return True


def reindex_all(svc: Services) -> list[IngestResult]:
    """Re-embed every stored PDF with the current embedding model (use after switching modes)."""
    results = []
    for doc in svc.registry.list():
        path = svc.settings.docs_dir / f"{doc.doc_id}.pdf"
        if path.exists():
            results.append(ingest_pdf(svc, doc.filename, path.read_bytes(), force=True))
    return results
