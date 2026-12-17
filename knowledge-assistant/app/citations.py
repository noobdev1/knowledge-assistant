"""STEP 6 of 6: Build citations that point back to the original documents.

Gemini writes "[1]" or "[T1]" inside its answer. Here we turn those markers into
structured citations the UI can show: document name, page, a text snippet, and a link
that opens the original PDF at that page (`/api/documents/<id>/file#page=<n>`).

We cite only what the model actually used, and we silently drop any marker that points
at a passage that does not exist. A fabricated citation is worse than no citation.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .store import Hit

_MARKER = re.compile(r"\[([^\[\]]+)\]")


@dataclass
class Citation:
    tag: str                      # "1" for a document passage, "T1" for an external API call
    kind: str                     # "document" | "api"
    title: str                    # file name, or API name
    snippet: str
    url: str                      # opens the PDF at the right page / the API call URL
    doc_id: str | None = None
    page: int | None = None
    score: float | None = None


def extract_tags(answer: str) -> list[str]:
    """Find every cited tag, in order of first appearance. Accepts "[1]", "[1][2]" and "[1, 2]"."""
    seen: list[str] = []
    for group in _MARKER.findall(answer):
        for part in group.split(","):
            tag = part.strip().upper()
            if re.fullmatch(r"T?\d+", tag) and tag not in seen:
                seen.append(tag)
    return seen


def build_citations(answer: str, hits: list[Hit], tool_results: list[dict[str, Any]]) -> list[Citation]:
    citations: list[Citation] = []
    for tag in extract_tags(answer):
        if tag.startswith("T"):
            idx = int(tag[1:]) - 1
            if 0 <= idx < len(tool_results):
                r = tool_results[idx]
                citations.append(Citation(tag, "api", r.get("source", "External API"),
                                          r.get("summary", "")[:300], r.get("source_url", "")))
        else:
            idx = int(tag) - 1
            if 0 <= idx < len(hits):
                h = hits[idx]
                snippet = " ".join(h.text.split())
                citations.append(Citation(
                    tag, "document", h.filename,
                    snippet[:300] + ("..." if len(snippet) > 300 else ""),
                    f"/api/documents/{h.doc_id}/file#page={h.page}",
                    doc_id=h.doc_id, page=h.page, score=round(h.score, 3),
                ))
    return citations
