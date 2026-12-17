"""The Gemini adapters can't be called without a key, so we test them against a fake client.

The fake returns real google-genai response objects, so this checks our code builds valid
requests (function declarations, function-response parts) and parses real response shapes.
"""
from types import SimpleNamespace

from google.genai import types

from app.embeddings import GeminiEmbedder
from app.llm import GeminiLLM, Message, ToolCall
from app.tools import TOOLS


class FakeModels:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def generate_content(self, **kw):
        self.calls.append(kw)
        return self.responses.pop(0)

    def embed_content(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[3.0, 4.0, 0.0]) for _ in kw["contents"]])


def reply(*parts):
    return types.GenerateContentResponse(candidates=[types.Candidate(content=types.Content(role="model", parts=list(parts)))])


def test_gemini_llm_function_call_roundtrip():
    call = types.Part.from_function_call(name="get_exchange_rate", args={"amount": 200, "from_currency": "USD", "to_currency": "EUR"})
    models = FakeModels([reply(call), reply(types.Part.from_text(text="About 186 EUR [T1]."))])
    llm = GeminiLLM(SimpleNamespace(models=models), "gemini-test")
    tools = list(TOOLS.values())

    first = llm.generate("sys", [Message("user", "PASSAGES: ...")], tools)
    assert first.tool_calls == [ToolCall("get_exchange_rate", {"amount": 200, "from_currency": "USD", "to_currency": "EUR"})]
    cfg = models.calls[0]["config"]
    assert [d.name for d in cfg.tools[0].function_declarations] == ["get_exchange_rate", "get_public_holidays"]
    assert cfg.automatic_function_calling.disable is True

    history = [Message("user", "q"), Message("assistant", "", tool_calls=first.tool_calls, raw=first.raw),
               Message("tool", tool_name="get_exchange_rate", tool_result={"summary": "ok"}),
               Message("tool", tool_name="get_public_holidays", tool_result={"summary": "ok"})]
    final = llm.generate("sys", history, tools)
    assert final.text == "About 186 EUR [T1]."
    sent = models.calls[1]["contents"]
    assert [c.role for c in sent] == ["user", "model", "user"]
    assert len(sent[2].parts) == 2                      # both tool results travel in ONE user turn


def test_gemini_embedder_normalises_and_sets_task_type():
    models = FakeModels([])
    emb = GeminiEmbedder(SimpleNamespace(models=models), "gemini-embedding-001", 3)
    vec = emb.embed_query("hello")
    assert vec == [0.6, 0.8, 0.0]
    assert models.calls[0]["config"].task_type == "RETRIEVAL_QUERY"
    emb.embed_documents(["a"] * 120)                     # 120 texts -> 3 batches of <= 50
    assert len(models.calls) == 4 and models.calls[1]["config"].task_type == "RETRIEVAL_DOCUMENT"
