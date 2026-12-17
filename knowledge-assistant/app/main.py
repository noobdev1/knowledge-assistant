"""HTTP API + web UI.

    POST   /api/documents            upload PDFs        -> STEPS 1-3 (ingest, chunk+embed, store)
    GET    /api/documents            list documents
    DELETE /api/documents/{id}       remove a document and its vectors
    GET    /api/documents/{id}/file  the original PDF   -> STEP 6 (what a citation link opens)
    POST   /api/ask                  ask a question     -> STEPS 4-6 (retrieve, Gemini, citations)
    GET    /api/health               mode / counts
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .agent import answer_question
from .config import Settings
from .ingest import IngestError, delete_document, ingest_pdf
from .services import Services, build_services

STATIC = Path(__file__).parent / "static"


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)


def create_app(svc: Services | None = None) -> FastAPI:
    svc = svc or build_services(Settings())
    app = FastAPI(title="Enterprise Knowledge Assistant")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/health")
    def health():
        return {
            "mode": svc.settings.resolved_mode,       # "gemini" or "stub"
            "llm": svc.llm.name,
            "embedder": svc.embedder.name,
            "documents": len(svc.registry.list()),
            "chunks": svc.store.count(),
        }

    # ---- STEP 1 entry point: PDFs arrive here -------------------------------
    @app.post("/api/documents")
    def upload(files: list[UploadFile] = File(...)):
        results = []
        for f in files:
            try:
                results.append(asdict(ingest_pdf(svc, f.filename or "document.pdf", f.file.read())))
            except IngestError as exc:
                results.append({"filename": f.filename, "status": "failed", "error": str(exc)})
        return {"results": results}

    @app.get("/api/documents")
    def list_documents():
        return [asdict(d) for d in svc.registry.list()]

    @app.delete("/api/documents/{doc_id}")
    def remove(doc_id: str):
        if not delete_document(svc, doc_id):
            raise HTTPException(404, "Unknown document")
        return {"deleted": doc_id}

    # ---- STEP 6 target: the original PDF a citation links to ------------------
    @app.get("/api/documents/{doc_id}/file")
    def original_pdf(doc_id: str):
        doc = svc.registry.get(doc_id)         # lookup by registry => no path traversal possible
        path = svc.settings.docs_dir / f"{doc_id}.pdf"
        if not doc or not path.exists():
            raise HTTPException(404, "Unknown document")
        return FileResponse(path, media_type="application/pdf", filename=doc.filename,
                            content_disposition_type="inline")

    # ---- STEPS 4-6 entry point: a question arrives here -------------------------
    @app.post("/api/ask")
    def ask(req: AskRequest):
        try:
            return asdict(answer_question(svc, req.question, req.top_k))
        except Exception as exc:   # Gemini quota / auth / network problems
            raise HTTPException(502, f"The model call failed: {type(exc).__name__}: {exc}") from exc

    return app


def app_factory() -> FastAPI:   # for: uvicorn app.main:app_factory --factory
    return create_app()
