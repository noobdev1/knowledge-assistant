"""STEP 2 of 6 (first half): Chunk the documents.

Why chunk at all? An embedding model squeezes a piece of text into one vector.
If we embedded a whole 80-page contract as one vector, every question would match
it "a bit" and nothing precisely. Small passages (about a paragraph) give sharp
matches, and they also keep the prompt we send to Gemini small and cheap.

Rules this chunker follows:
  * A chunk never crosses a page boundary. That way "page N" in a citation is exact.
  * We prefer to break at paragraph or sentence ends, not in the middle of a sentence.
  * Neighbouring chunks on the same page share a little overlap, so a fact that
    sits on the border between two chunks is still found whole in one of them.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_BLANK_LINE = re.compile(r"\n\s*\n")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str      # unique and stable: "<doc_id>:p<page>:c<n>", so re-ingesting overwrites cleanly
    doc_id: str
    filename: str
    page: int          # 1-based page number, used for the citation
    index: int         # running number of this chunk within the document
    text: str


def _split_units(page_text: str, size: int) -> list[str]:
    """Break a page into small "units" (paragraphs, or sentences if a paragraph is huge)."""
    units: list[str] = []
    for para in _BLANK_LINE.split(page_text):
        para = " ".join(para.split())          # collapse the line breaks PDFs put everywhere
        if not para:
            continue
        if len(para) <= size:
            units.append(para)
            continue
        for sentence in _SENTENCE_END.split(para):
            while len(sentence) > size:        # a single endless "sentence": cut on a space
                cut = sentence.rfind(" ", 0, size)
                cut = cut if cut > 0 else size
                units.append(sentence[:cut].strip())
                sentence = sentence[cut:].strip()
            if sentence:
                units.append(sentence)
    return units


def _tail_for_overlap(text: str, overlap: int) -> str:
    if overlap <= 0 or len(text) <= overlap:
        return text if overlap > 0 else ""
    tail = text[-overlap:]
    space = tail.find(" ")                     # start the overlap on a word boundary
    return tail[space + 1:] if space != -1 else tail


def chunk_document(
    doc_id: str,
    filename: str,
    pages: list[str],
    size: int = 1000,
    overlap: int = 150,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    counter = 0
    for page_no, page_text in enumerate(pages, start=1):
        buffer = ""
        page_chunks: list[str] = []
        for unit in _split_units(page_text, size):
            candidate = f"{buffer} {unit}".strip() if buffer else unit
            if buffer and len(candidate) > size:
                page_chunks.append(buffer)
                buffer = f"{_tail_for_overlap(buffer, overlap)} {unit}".strip()
            else:
                buffer = candidate
        if buffer and (not page_chunks or buffer != page_chunks[-1]):
            page_chunks.append(buffer)
        for text in page_chunks:
            chunks.append(Chunk(f"{doc_id}:p{page_no}:c{counter}", doc_id, filename, page_no, counter, text))
            counter += 1
    return chunks
