"""Settings for the Knowledge Assistant.

Everything is read from environment variables (or a local .env file), so the same
code runs on a laptop today and on Cloud Run tomorrow without edits.

The six steps of the pipeline are tagged in the code with "STEP n of 6" comments:

    STEP 1  Ingest PDF documents                  -> app/pdf_loader.py, app/ingest.py
    STEP 2  Chunk and embed them                  -> app/chunking.py, app/embeddings.py
    STEP 3  Store the vectors in a database       -> app/store.py
    STEP 4  Retrieve relevant passages            -> app/retrieval.py
    STEP 5  Gemini answers, grounded in passages  -> app/prompts.py, app/llm.py, app/agent.py
    STEP 6  Citations back to the original PDFs   -> app/citations.py, app/main.py, app/static/index.html
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent   # project folder, so paths do not depend on where you launch from


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    # --- Gemini access -----------------------------------------------------
    # Option A: a Google AI Studio key (simplest, good for learning).
    gemini_api_key: str | None = None
    google_api_key: str | None = None
    # Option B: Vertex AI on a GCP project (enterprise path, uses IAM, no key in code).
    use_vertex: bool = False
    google_cloud_project: str | None = None
    google_cloud_location: str = "us-central1"

    gemini_model: str = "gemini-2.5-flash"
    embed_model: str = "gemini-embedding-001"
    embed_dim: int = 768

    # "auto" picks Gemini when credentials exist, otherwise the offline stub.
    mode: Literal["auto", "gemini", "stub"] = "auto"

    # --- storage -----------------------------------------------------------
    data_dir: Path = ROOT / "data"

    # --- pipeline tuning ---------------------------------------------------
    top_k: int = 6              # how many passages we hand to Gemini
    chunk_chars: int = 1000     # target chunk size, in characters
    chunk_overlap: int = 150    # characters repeated between neighbouring chunks
    max_upload_mb: int = 50
    max_tool_rounds: int = 3    # how many times the agent may call external APIs per question

    @property
    def api_key(self) -> str | None:
        return self.gemini_api_key or self.google_api_key

    @property
    def resolved_mode(self) -> str:
        if self.mode != "auto":
            return self.mode
        return "gemini" if (self.api_key or self.use_vertex) else "stub"

    @property
    def docs_dir(self) -> Path:
        return self.data_dir / "docs"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def registry_path(self) -> Path:
        return self.data_dir / "registry.db"
