"""STEP 2 of 6 (second half): Embed the chunks.

An embedding is a list of numbers (a vector) that captures the *meaning* of a
piece of text. Two passages that talk about the same thing end up with vectors
that point in similar directions, even if they share no words. That is what lets
"How many days off do I get?" find a paragraph titled "Annual leave entitlement".

Two embedders live here:
  * GeminiEmbedder - the real one (Gemini embedding model, via AI Studio or Vertex AI).
  * HashEmbedder   - an offline stand-in that only matches shared words. It exists so
                     the whole app, and the tests, run with no API key and no network.
                     Retrieval quality is far lower than Gemini; it is for development.

Both produce L2-normalised vectors, so a plain dot product equals cosine similarity.
"""
from __future__ import annotations

import hashlib
import math
import re
import time
from typing import Protocol

from .config import Settings


class Embedder(Protocol):
    name: str   # also names the vector collection, so vectors from different models never mix
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


def _normalise(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


# --------------------------------------------------------------------------
# Offline stand-in
# --------------------------------------------------------------------------
_STOPWORDS = frozenset(
    "a an and are as at be by can do does for from has have how i in is it of on or our that the "
    "their there this to was we what when where which who why will with you your my me if not no".split()
)


def _stem(token: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    return token


class HashEmbedder:
    """Bag-of-words "feature hashing": each word bumps a few slots of a fixed-size vector."""

    dim = 512
    name = "stub-hash-512"

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            if token in _STOPWORDS:
                continue
            digest = hashlib.blake2b(_stem(token).encode(), digest_size=8).digest()
            slot = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vec[slot] += sign
        return _normalise(vec)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


# --------------------------------------------------------------------------
# Real thing: Gemini embeddings
# --------------------------------------------------------------------------
class GeminiEmbedder:
    BATCH = 50   # texts per API call

    def __init__(self, client, model: str, dim: int):
        from google.genai import types

        self._client = client
        self._types = types
        self._model = model
        self.dim = dim
        self.name = f"{model}-{dim}"

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        out: list[list[float]] = []
        for start in range(0, len(texts), self.BATCH):
            batch = texts[start : start + self.BATCH]
            response = _with_retries(
                lambda: self._client.models.embed_content(
                    model=self._model,
                    contents=batch,
                    config=self._types.EmbedContentConfig(
                        # Gemini embeds documents and questions slightly differently on
                        # purpose: tell it which one this is for better matching.
                        task_type=task_type,
                        output_dimensionality=self.dim,
                    ),
                )
            )
            # Truncated (non-3072) Gemini embeddings are not unit length, so normalise.
            out.extend(_normalise(list(e.values)) for e in response.embeddings)
        return out

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "RETRIEVAL_QUERY")[0]


def _with_retries(call, attempts: int = 5):
    """Retry on rate limits (429) and temporary server errors, with growing pauses."""
    from google.genai import errors

    for attempt in range(attempts):
        try:
            return call()
        except errors.APIError as exc:
            retryable = getattr(exc, "code", None) in (429, 500, 502, 503, 504)
            if not retryable or attempt == attempts - 1:
                raise
            time.sleep(2**attempt)


def make_gemini_client(settings: Settings):
    from google import genai

    if settings.use_vertex:
        return genai.Client(
            vertexai=True,
            project=settings.google_cloud_project,
            location=settings.google_cloud_location,
        )
    return genai.Client(api_key=settings.api_key)


def make_embedder(settings: Settings, client=None) -> Embedder:
    if settings.resolved_mode == "gemini":
        return GeminiEmbedder(client or make_gemini_client(settings), settings.embed_model, settings.embed_dim)
    return HashEmbedder()
