"""STEP 4 of 6: Retrieve the passages relevant to a question."""
from __future__ import annotations

from .services import Services
from .store import Hit


def retrieve(svc: Services, question: str, k: int | None = None) -> list[Hit]:
    # We embed the *question* with the same model that embedded the chunks. Because
    # similar meanings sit close together in vector space, asking the database for
    # the nearest vectors returns the passages most likely to contain the answer,
    # even when the question and the passage use different words.
    query_vector = svc.embedder.embed_query(question)
    hits = svc.store.query(query_vector, k or svc.settings.top_k)

    # Drop passages with no similarity at all, so Gemini is never handed pure noise.
    # (If nothing survives, the assistant says it found nothing instead of guessing.)
    return [h for h in hits if h.score > 0.0]
