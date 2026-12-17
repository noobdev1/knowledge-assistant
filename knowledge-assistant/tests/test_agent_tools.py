"""Agent + external API tests (the HTTP layer is faked, so no network is needed)."""
import pytest
from fastapi.testclient import TestClient

from app import tools
from app.agent import answer_question
from app.ingest import ingest_pdf
from app.main import create_app


def fake_fetch(url, params):
    assert "frankfurter" in url
    return {"amount": params["amount"], "base": params["from"], "date": "2026-12-16",
            "rates": {params["to"]: round(params["amount"] * 0.93, 2)}}


def test_exchange_rate_tool_validates_input(monkeypatch):
    monkeypatch.setattr(tools, "fetch_json", fake_fetch)
    ok = tools.get_exchange_rate({"amount": 200, "from_currency": "usd", "to_currency": "eur"})
    assert "186.00 EUR" in ok["summary"]
    for bad in ({"amount": -5, "from_currency": "USD", "to_currency": "EUR"},
                {"amount": 5, "from_currency": "US;DROP", "to_currency": "EUR"}):
        with pytest.raises(tools.ToolError):
            tools.get_exchange_rate(bad)


def test_non_allowlisted_host_is_refused():
    with pytest.raises(tools.ToolError):
        tools.fetch_json("https://evil.example.com/x", {})


def test_agent_calls_external_api_and_cites_it(svc, monkeypatch):
    monkeypatch.setattr(tools, "fetch_json", fake_fetch)
    ans = answer_question(svc, "Please convert 200 USD to EUR")
    assert [t.name for t in ans.tool_calls] == ["get_exchange_rate"] and ans.tool_calls[0].ok
    api = [c for c in ans.citations if c.kind == "api"]
    assert api and "api.frankfurter.dev" in api[0].url


def test_tool_failure_is_reported_not_crashed(svc, monkeypatch):
    def boom(url, params):
        raise tools.ToolError("service down")
    monkeypatch.setattr(tools, "fetch_json", boom)
    ans = answer_question(svc, "convert 10 USD to EUR")
    assert ans.tool_calls and not ans.tool_calls[0].ok


def test_http_api_end_to_end(svc, sample_pdfs):
    client = TestClient(create_app(svc))
    pdf = next(sample_pdfs.glob("Travel*.pdf"))
    up = client.post("/api/documents", files=[("files", (pdf.name, pdf.read_bytes(), "application/pdf")),
                                              ("files", ("bad.pdf", b"hello", "application/pdf"))])
    results = up.json()["results"]
    assert results[0]["status"] == "ingested" and results[1]["status"] == "failed"

    body = client.post("/api/ask", json={"question": "What is the nightly hotel limit?"}).json()
    cite = body["citations"][0]
    assert cite["title"] == pdf.name and "USD 200" in body["answer"]

    original = client.get(cite["url"].split("#")[0])      # what the UI opens when a chip is clicked
    assert original.status_code == 200 and original.content.startswith(b"%PDF")
    assert client.get("/api/documents/../../etc/passwd/file").status_code == 404
    assert client.post("/api/ask", json={"question": "x"}).status_code == 422
    assert client.get("/api/health").json()["mode"] == "stub"
