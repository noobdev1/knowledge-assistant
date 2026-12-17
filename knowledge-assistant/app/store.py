"""STEP 3 of 6: Store the vectors in a database.

Two small databases cooperate:

  * Chroma (VectorStore) holds one row per chunk: its vector, its text and a bit of
    metadata (document, filename, page). Chroma builds an approximate-nearest-neighbour
    index (HNSW), so "find the 6 chunks closest to this question" stays fast with
    hundreds of thousands of chunks, which is what 10,000 documents turns into.

  * SQLite (Registry) holds one row per *document*: name, pages, chunk count, when it
    was ingested. It answers "what documents do we have?" without scanning vectors.

Going to GCP later: swap VectorStore for Vertex AI Vector Search or AlloyDB/Cloud SQL
with pgvector; swap Registry for Cloud SQL. The rest of the app only sees these two classes.
"""
from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

import chromadb

from .chunking import Chunk


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    doc_id: str
    filename: str
    page: int
    text: str
    score: float   # cosine similarity, 1.0 = identical direction


class VectorStore:
    def __init__(self, path: Path, collection: str):
        path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(path))
        # One collection per embedding model: vectors from different models are not comparable.
        self._col = self._client.get_or_create_collection(
            name=_safe_name(collection), metadata={"hnsw:space": "cosine"}
        )

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        # "Upsert" = insert or overwrite by id, so re-ingesting a document never duplicates it.
        for start in range(0, len(chunks), 500):
            part = chunks[start : start + 500]
            self._col.upsert(
                ids=[c.chunk_id for c in part],
                embeddings=vectors[start : start + 500],
                documents=[c.text for c in part],
                metadatas=[
                    {"doc_id": c.doc_id, "filename": c.filename, "page": c.page, "chunk_index": c.index}
                    for c in part
                ],
            )

    def query(self, vector: list[float], k: int) -> list[Hit]:
        if self._col.count() == 0:
            return []
        res = self._col.query(query_embeddings=[vector], n_results=min(k, self._col.count()))
        hits = []
        for cid, text, meta, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        ):
            hits.append(Hit(cid, meta["doc_id"], meta["filename"], int(meta["page"]), text, 1.0 - float(dist)))
        return hits

    def has_doc(self, doc_id: str) -> bool:
        return bool(self._col.get(where={"doc_id": doc_id}, limit=1)["ids"])

    def delete_doc(self, doc_id: str) -> None:
        self._col.delete(where={"doc_id": doc_id})

    def count(self) -> int:
        return self._col.count()


def _safe_name(name: str) -> str:
    # Chroma collection names allow letters, digits, ".", "_" and "-" only.
    cleaned = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in name)
    return ("c_" + cleaned)[:63].rstrip("._-") or "chunks"


@dataclass(frozen=True)
class DocRecord:
    doc_id: str
    filename: str
    pages: int
    chunks: int
    size_bytes: int
    ingested_at: float


class Registry:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path = path
        with self._conn() as c:
            c.execute(
                """CREATE TABLE IF NOT EXISTS documents (
                       doc_id TEXT PRIMARY KEY, filename TEXT NOT NULL, pages INTEGER NOT NULL,
                       chunks INTEGER NOT NULL, size_bytes INTEGER NOT NULL, ingested_at REAL NOT NULL)"""
            )

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self._path)   # a fresh connection per call keeps threads safe

    def add(self, doc: DocRecord) -> None:
        with self._conn() as c:
            c.execute("INSERT OR REPLACE INTO documents VALUES (?,?,?,?,?,?)", tuple(vars(doc).values()))

    def get(self, doc_id: str) -> DocRecord | None:
        with self._conn() as c:
            row = c.execute("SELECT * FROM documents WHERE doc_id=?", (doc_id,)).fetchone()
        return DocRecord(*row) if row else None

    def list(self) -> list[DocRecord]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM documents ORDER BY ingested_at DESC").fetchall()
        return [DocRecord(*r) for r in rows]

    def delete(self, doc_id: str) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM documents WHERE doc_id=?", (doc_id,))


def now() -> float:
    return time.time()
