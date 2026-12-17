"""The question-answering agent: ties STEPS 4, 5 and 6 together, plus the external-API tools.

    question --(4)--> relevant passages --(5)--> Gemini (may call tools) --(6)--> answer + citations
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .citations import Citation, build_citations, extract_tags
from .llm import Message
from .prompts import SYSTEM_PROMPT, build_user_prompt
from .retrieval import retrieve
from .services import Services
from .tools import TOOLS, ToolError


@dataclass
class ToolTrace:
    name: str
    args: dict[str, Any]
    ok: bool
    summary: str


@dataclass
class Answer:
    answer: str
    citations: list[Citation]
    tool_calls: list[ToolTrace] = field(default_factory=list)
    retrieved: int = 0
    model: str = ""
    warnings: list[str] = field(default_factory=list)


def answer_question(svc: Services, question: str, top_k: int | None = None) -> Answer:
    # ---- STEP 4 of 6: Retrieve --------------------------------------------
    # Find the passages in the vector database that are closest in meaning to the question.
    hits = retrieve(svc, question, top_k)

    # ---- STEP 5 of 6: Generate a grounded answer with Gemini ---------------
    # We hand Gemini (a) the rules, (b) the numbered passages, (c) the question.
    # Gemini may answer straight away, or - if the documents cannot supply a live fact
    # such as today's exchange rate - ask us to call an external API first. That
    # back-and-forth is the "simple agent": the model chooses, our code executes.
    messages = [Message("user", build_user_prompt(question, hits))]
    tool_results: list[dict[str, Any]] = []
    traces: list[ToolTrace] = []
    tools = list(TOOLS.values())

    turn = svc.llm.generate(SYSTEM_PROMPT, messages, tools)
    rounds = 0
    while turn.tool_calls and rounds < svc.settings.max_tool_rounds:
        rounds += 1
        messages.append(Message("assistant", turn.text, tool_calls=turn.tool_calls, raw=turn.raw))
        for call in turn.tool_calls:
            spec = TOOLS.get(call.name)
            try:
                if spec is None:
                    raise ToolError(f"Unknown tool: {call.name}")
                result = spec.run(call.args)             # <- the actual external API request
                tool_results.append(result)
                tag = f"T{len(tool_results)}"
                traces.append(ToolTrace(call.name, call.args, True, result["summary"]))
                payload = {"citation_tag": tag, "summary": result["summary"]}
            except ToolError as exc:
                # Tell the model the call failed so it can explain, instead of crashing the request.
                payload = {"error": str(exc)}
                traces.append(ToolTrace(call.name, call.args, False, str(exc)))
            messages.append(Message("tool", tool_name=call.name, tool_result=payload))
        # On the last allowed round we withhold the tools, forcing a final text answer.
        turn = svc.llm.generate(SYSTEM_PROMPT, messages, tools if rounds < svc.settings.max_tool_rounds else [])

    # ---- STEP 6 of 6: Citations ---------------------------------------------
    # Turn the [1] / [T1] markers in the answer into links to the original documents
    # (page-accurate) or to the API call that supplied a live fact.
    text = turn.text or "I couldn't find that in the documents."
    citations = build_citations(text, hits, tool_results)

    warnings: list[str] = []
    if not citations and "couldn't find" not in text.lower():
        warnings.append("This answer has no citations; treat it with caution.")
    dropped = set(extract_tags(text)) - {c.tag for c in citations}
    if dropped:
        warnings.append(f"The model cited sources that do not exist and they were removed: {sorted(dropped)}")

    return Answer(text, citations, traces, len(hits), svc.llm.name, warnings)
