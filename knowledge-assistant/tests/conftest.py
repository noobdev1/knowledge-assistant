import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from app.config import Settings  # noqa: E402
from app.services import build_services  # noqa: E402
from make_sample_docs import DOCS, make_pdf  # noqa: E402


@pytest.fixture()
def svc(tmp_path):
    """A fully offline setup (stub embedder + stub LLM) using a throwaway data folder."""
    return build_services(Settings(mode="stub", data_dir=tmp_path / "data", _env_file=None))


@pytest.fixture(scope="session")
def sample_pdfs(tmp_path_factory):
    folder = tmp_path_factory.mktemp("samples")
    for name, sections in DOCS.items():
        make_pdf(folder / name, name.removesuffix(".pdf"), sections)
    return folder
