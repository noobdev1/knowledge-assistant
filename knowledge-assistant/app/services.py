"""Wires the pieces together once, so the API, the CLI and the tests all share one setup."""
from __future__ import annotations

from dataclasses import dataclass

from .config import Settings
from .embeddings import Embedder, make_embedder, make_gemini_client
from .llm import LLM, make_llm
from .store import Registry, VectorStore


@dataclass
class Services:
    settings: Settings
    embedder: Embedder
    store: VectorStore
    registry: Registry
    llm: LLM


def build_services(settings: Settings | None = None) -> Services:
    settings = settings or Settings()
    settings.docs_dir.mkdir(parents=True, exist_ok=True)
    client = make_gemini_client(settings) if settings.resolved_mode == "gemini" else None
    embedder = make_embedder(settings, client)
    return Services(
        settings=settings,
        embedder=embedder,
        store=VectorStore(settings.chroma_dir, collection=embedder.name),
        registry=Registry(settings.registry_path),
        llm=make_llm(settings, client),
    )
