"""STEP 5 of 6 (model side): ask Gemini to write the grounded answer.

The agent talks to a tiny provider-neutral interface (`LLM.generate`). Two implementations:
  * GeminiLLM - the real model, using Gemini function calling for the external-API tools.
  * StubLLM   - an offline stand-in that answers extractively from the passages. It lets
                the app and tests run with no key. It is NOT a language model.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Protocol

from .config import Settings
from .embeddings import _with_retries, make_gemini_client
from .tools import ToolSpec


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]


@dataclass
class Message:
    role: str                                   # "user" | "assistant" | "tool"
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)   # on assistant messages
    tool_name: str | None = None                # on tool messages
    tool_result: dict[str, Any] | None = None   # on tool messages
    raw: Any = None                             # provider-native object, kept so nothing is lost


@dataclass
class LLMTurn:
    text: str
    tool_calls: list[ToolCall]
    raw: Any = None


class LLM(Protocol):
    name: str

    def generate(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> LLMTurn: ...


# --------------------------------------------------------------------------
class GeminiLLM:
    def __init__(self, client, model: str):
        from google.genai import types

        self._client, self._types, self._model = client, types, model
        self.name = model

    def _to_contents(self, messages: list[Message]) -> list:
        t = self._types
        contents: list = []
        prev_was_tool = False
        for m in messages:
            if m.role == "user":
                contents.append(t.Content(role="user", parts=[t.Part.from_text(text=m.text)]))
            elif m.role == "assistant":
                # Reuse Gemini's own reply object when we have it: newer Gemini models attach
                # hidden "thought signatures" that must be sent back with function calls.
                contents.append(m.raw or t.Content(role="model", parts=[t.Part.from_text(text=m.text)]))
            else:  # tool result: all results for one assistant turn share a single "user" Content
                part = t.Part.from_function_response(name=m.tool_name, response=m.tool_result)
                if prev_was_tool:
                    contents[-1].parts.append(part)
                else:
                    contents.append(t.Content(role="user", parts=[part]))
            prev_was_tool = m.role == "tool"
        return contents

    def generate(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> LLMTurn:
        t = self._types
        config = t.GenerateContentConfig(
            system_instruction=system,
            temperature=0.2,                       # low: we want faithful, repeatable answers
            tools=[t.Tool(function_declarations=[
                t.FunctionDeclaration(name=x.name, description=x.description, parameters_json_schema=x.parameters)
                for x in tools
            ])] if tools else None,
            # We run the tool loop ourselves (agent.py) so we can log and cite each call.
            automatic_function_calling=t.AutomaticFunctionCallingConfig(disable=True),
        )
        resp = _with_retries(
            lambda: self._client.models.generate_content(
                model=self._model, contents=self._to_contents(messages), config=config
            )
        )
        candidate = resp.candidates[0] if resp.candidates else None
        parts = (candidate.content.parts or []) if candidate and candidate.content else []
        text = "".join(p.text for p in parts if getattr(p, "text", None) and not getattr(p, "thought", False))
        calls = [ToolCall(p.function_call.name, dict(p.function_call.args or {})) for p in parts if p.function_call]
        return LLMTurn(text.strip(), calls, candidate.content if candidate else None)


# --------------------------------------------------------------------------
_CURRENCY = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*([A-Za-z]{3})\s+(?:in|to|into)\s+([A-Za-z]{3})\b")
_HOLIDAYS = re.compile(r"holidays?\s+(?:in|for)\s+([A-Za-z]{2})\b.*?(20\d\d)", re.I)
_STOP = {"the", "a", "an", "is", "are", "of", "to", "in", "and", "for", "what", "how", "do", "does", "our", "my", "i"}


class StubLLM:
    """Keyword-based stand-in: picks the best sentences from the passages and cites them."""

    name = "stub-extractive"

    def generate(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> LLMTurn:
        prompt = messages[0].text
        question = prompt.rsplit("QUESTION:", 1)[-1].strip()
        tool_msgs = [m for m in messages if m.role == "tool"]
        names = {t.name for t in tools}

        if tool_msgs:       # we already called tools: report their results
            lines = [f"{m.tool_result.get('summary', m.tool_result)} [T{i}]" for i, m in enumerate(tool_msgs, 1)]
            return LLMTurn("\n".join(lines), [])

        if "get_exchange_rate" in names and (m := _CURRENCY.search(question)):
            amount = float(m.group(1).replace(",", ""))
            return LLMTurn("", [ToolCall("get_exchange_rate", {
                "amount": amount, "from_currency": m.group(2), "to_currency": m.group(3)})])
        if "get_public_holidays" in names and (m := _HOLIDAYS.search(question)):
            return LLMTurn("", [ToolCall("get_public_holidays", {"country_code": m.group(1), "year": int(m.group(2))})])

        passages = re.findall(r"\[(\d+)\] \(([^)]*)\)\n(.*?)(?=\n\n\[\d+\] \(|\n\nQUESTION:)", prompt, re.S)
        words = {w for w in re.findall(r"[a-z0-9]+", question.lower()) if w not in _STOP}
        scored = []
        for num, _src, text in passages:
            for sentence in re.split(r"(?<=[.!?])\s+", " ".join(text.split())):
                overlap = len(words & set(re.findall(r"[a-z0-9]+", sentence.lower())))
                if overlap:
                    scored.append((overlap, int(num), sentence))
        if not scored:
            return LLMTurn("I couldn't find that in the documents.", [])
        top = max(s[0] for s in scored)
        # keep only sentences nearly as relevant as the best one, so weak keyword matches don't tag along
        best = sorted((s for s in scored if s[0] >= max(1, top - 1)), key=lambda s: (-s[0], s[1]))[:3]
        return LLMTurn("\n".join(f"{s} [{n}]" for _, n, s in best), [])


def make_llm(settings: Settings, client=None) -> LLM:
    if settings.resolved_mode == "gemini":
        return GeminiLLM(client or make_gemini_client(settings), settings.gemini_model)
    return StubLLM()
