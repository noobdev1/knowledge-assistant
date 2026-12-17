"""STEP 1 of 6: Ingest PDF documents (reading the PDF itself).

This file turns raw PDF bytes into plain text, one string per page. We keep the
pages separate on purpose: later, every chunk remembers which page it came from,
and that page number is what lets the UI open the original PDF at exactly the
right spot when a user clicks a citation (STEP 6).
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field

from pypdf import PdfReader
from pypdf.errors import PdfReadError


class PdfError(ValueError):
    """Raised when a file is not a readable, text-bearing PDF."""


@dataclass
class LoadedPdf:
    pages: list[str]                       # index 0 == page 1
    warnings: list[str] = field(default_factory=list)


def looks_like_pdf(data: bytes) -> bool:
    # Real PDFs start with "%PDF-" (some put a few junk bytes in front, so we
    # look in the first 1 KB). This stops someone uploading a renamed .exe or .html.
    return b"%PDF-" in data[:1024]


def load_pdf(data: bytes) -> LoadedPdf:
    """Extract text from every page of a PDF.

    Limitation (deliberate, to keep the project simple): scanned PDFs that are
    only images contain no text layer, so we report them instead of guessing.
    Adding OCR (e.g. Document AI on GCP) would slot in right here.
    """
    if not looks_like_pdf(data):
        raise PdfError("File does not look like a PDF.")
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            # Many "protected" PDFs only have an owner password and open with an empty one.
            if not reader.decrypt(""):
                raise PdfError("PDF is password protected.")
        pages = [(page.extract_text() or "") for page in reader.pages]
    except PdfReadError as exc:
        raise PdfError(f"Could not read PDF: {exc}") from exc

    warnings: list[str] = []
    empty = [i + 1 for i, text in enumerate(pages) if not text.strip()]
    if empty and len(empty) == len(pages):
        raise PdfError("PDF has no extractable text (scanned images? OCR is not supported).")
    if empty:
        warnings.append(f"No text found on page(s): {empty[:10]}")
    return LoadedPdf(pages=pages, warnings=warnings)
