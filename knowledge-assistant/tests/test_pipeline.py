"""Tests for the six steps, running fully offline."""
import pytest

from app.agent import answer_question
from app.chunking import chunk_document
from app.citations import build_citations, extract_tags
from app.ingest import IngestError, delete_document, ingest_pdf
from app.retrieval import retrieve
from app.store import Hit


def ingest_all(svc, folder):
    return [ingest_pdf(svc, p.name, p.read_bytes()) for p in sorted(folder.glob("*.pdf"))]


# ---- STEP 1: ingest ----------------------------------------------------------
def test_ingest_is_idempotent_and_rejects_non_pdf(svc, sample_pdfs):
    pdf = next(sample_pdfs.glob("Leave*.pdf"))
    first = ingest_pdf(svc, pdf.name, pdf.read_bytes())
    second = ingest_pdf(svc, pdf.name, pdf.read_bytes())
    assert first.status == "ingested" and second.status == "already_indexed"
    assert svc.store.count() == first.chunks          # no duplicates
    with pytest.raises(IngestError):
        ingest_pdf(svc, "evil.pdf", b"<html>not a pdf</html>")


# ---- STEP 2: chunking ----------------------------------------------------------
def test_chunks_respect_pages_and_size():
    pages = ["Alpha sentence one. " * 80, "Second page text."]
    chunks = chunk_document("d1", "f.pdf", pages, size=300, overlap=50)
    assert all(len(c.text) <= 300 + 60 for c in chunks)
    assert {c.page for c in chunks} == {1, 2}
    assert [c.text for c in chunks if c.page == 2] == ["Second page text."]
    assert len({c.chunk_id for c in chunks}) == len(chunks)


# ---- STEPS 3 + 4: store and retrieve ---------------------------------------------
@pytest.mark.parametrize("question,filename,page", [
    ("What is the nightly hotel limit?", "Travel_and_Expense_Policy.pdf", 1),
    ("How many days of annual leave do employees get?", "Leave_and_Time_Off_Policy.pdf", 1),
    ("What is the liability cap in the Northwind agreement?", "Master_Services_Agreement_Northwind.pdf", 3),
    ("Within how many hours must a security incident be reported?", "Information_Security_Standard.pdf", 2),
    ("What are the API rate limits?", "Payments_API_Runbook.pdf", 1),
])
def test_retrieval_finds_right_document_and_page(svc, sample_pdfs, question, filename, page):
    ingest_all(svc, sample_pdfs)
    top = retrieve(svc, question)[0]
    assert (top.filename, top.page) == (filename, page)


# ---- STEPS 5 + 6: grounded answer with citations ----------------------------------
def test_answer_cites_original_document_page(svc, sample_pdfs):
    ingest_all(svc, sample_pdfs)
    ans = answer_question(svc, "How many days of paid parental leave do primary caregivers get?")
    assert "16 weeks" in ans.answer
    cite = ans.citations[0]
    assert cite.kind == "document" and cite.title == "Leave_and_Time_Off_Policy.pdf"
    assert cite.url == f"/api/documents/{cite.doc_id}/file#page={cite.page}"


def test_unknown_question_does_not_invent_an_answer(svc, sample_pdfs):
    ingest_all(svc, sample_pdfs)
    ans = answer_question(svc, "zxqv blorptastic wumbo?")
    assert "couldn't find" in ans.answer.lower() and ans.citations == []


def test_fabricated_citations_are_dropped():
    hits = [Hit("c1", "d1", "a.pdf", 3, "some text", 0.9)]
    cites = build_citations("Yes [1][7]. Also [T4].", hits, [])
    assert [c.tag for c in cites] == ["1"]
    assert extract_tags("see [1, 2] and [t3]") == ["1", "2", "T3"]


def test_delete_removes_vectors_and_file(svc, sample_pdfs):
    pdf = next(sample_pdfs.glob("Travel*.pdf"))
    r = ingest_pdf(svc, pdf.name, pdf.read_bytes())
    assert delete_document(svc, r.doc_id)
    assert svc.store.count() == 0 and not (svc.settings.docs_dir / f"{r.doc_id}.pdf").exists()
