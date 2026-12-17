"""External API tools the agent may call when the documents are not enough.

The documents hold *static* knowledge (policies, contracts, runbooks). Some questions
also need *live* facts: "What is our USD 200 hotel cap in EUR today?" needs today's
exchange rate, which no PDF can contain. The agent (agent.py) decides, per question,
whether to call one of these tools.

Safety choices:
  * Only allow-listed hosts can be called, so a model (or a prompt injected through a
    document) cannot make the server fetch arbitrary URLs.
  * Short timeouts, capped response size, strictly validated arguments.
  * Both APIs are free and need no key.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable

import httpx

ALLOWED_HOSTS = {"api.frankfurter.dev", "date.nager.at"}
MAX_RESPONSE_BYTES = 200_000


class ToolError(RuntimeError):
    pass


def fetch_json(url: str, params: dict[str, Any]) -> Any:
    host = httpx.URL(url).host
    if host not in ALLOWED_HOSTS:
        raise ToolError(f"Host not allowed: {host}")
    try:
        resp = httpx.get(url, params=params, timeout=10.0, follow_redirects=False)
    except httpx.HTTPError as exc:
        raise ToolError(f"Could not reach {host}: {exc}") from exc
    if resp.status_code == 204:
        return None
    if resp.status_code != 200:
        raise ToolError(f"{host} answered HTTP {resp.status_code}")
    if len(resp.content) > MAX_RESPONSE_BYTES:
        raise ToolError("Response too large.")
    return resp.json()


# --------------------------------------------------------------------------
def get_exchange_rate(args: dict[str, Any]) -> dict[str, Any]:
    try:
        amount = float(args.get("amount", 1))
    except (TypeError, ValueError):
        raise ToolError("amount must be a number")
    src, dst = str(args.get("from_currency", "")).upper(), str(args.get("to_currency", "")).upper()
    if not (0 < amount < 1e12) or not re.fullmatch(r"[A-Z]{3}", src) or not re.fullmatch(r"[A-Z]{3}", dst):
        raise ToolError("Need a positive amount and 3-letter currency codes such as USD and EUR.")
    url = "https://api.frankfurter.dev/v1/latest"
    data = fetch_json(url, {"amount": amount, "from": src, "to": dst})
    if not data or dst not in data.get("rates", {}):
        raise ToolError(f"No rate available for {src} to {dst}.")
    value = data["rates"][dst]
    return {
        "summary": f"{amount:g} {src} = {value:,.2f} {dst} (European Central Bank reference rate, {data['date']})",
        "source": "Frankfurter exchange-rate API",
        "source_url": f"{url}?amount={amount:g}&from={src}&to={dst}",
        "data": data,
    }


def get_public_holidays(args: dict[str, Any]) -> dict[str, Any]:
    country = str(args.get("country_code", "")).upper()
    try:
        year = int(args.get("year"))
    except (TypeError, ValueError):
        raise ToolError("year must be an integer")
    if not re.fullmatch(r"[A-Z]{2}", country) or not 1970 <= year <= 2100:
        raise ToolError("Need a 2-letter country code (US, DE, GB...) and a year.")
    url = f"https://date.nager.at/api/v3/PublicHolidays/{year}/{country}"
    data = fetch_json(url, {})
    if not data:
        raise ToolError(f"No public-holiday data for {country} in {year}.")
    lines = [f"{h['date']} {h['name']}" for h in data][:40]
    return {
        "summary": f"Public holidays in {country} for {year}: " + "; ".join(lines),
        "source": "Nager.Date public-holiday API",
        "source_url": url,
        "data": [{"date": h["date"], "name": h["name"]} for h in data][:40],
    }


# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]       # JSON-schema, shown to Gemini so it knows how to call the tool
    run: Callable[[dict[str, Any]], dict[str, Any]]


TOOLS: dict[str, ToolSpec] = {
    t.name: t
    for t in (
        ToolSpec(
            "get_exchange_rate",
            "Convert an amount between currencies using today's live exchange rate. Use when a "
            "question needs a current currency conversion (policy limits are often in another currency).",
            {
                "type": "object",
                "properties": {
                    "amount": {"type": "number", "description": "Amount to convert."},
                    "from_currency": {"type": "string", "description": "3-letter ISO code, e.g. USD."},
                    "to_currency": {"type": "string", "description": "3-letter ISO code, e.g. EUR."},
                },
                "required": ["amount", "from_currency", "to_currency"],
            },
            get_exchange_rate,
        ),
        ToolSpec(
            "get_public_holidays",
            "List the official public holidays of a country for a year. Use when a question about "
            "leave, working days or deadlines depends on actual calendar holidays.",
            {
                "type": "object",
                "properties": {
                    "country_code": {"type": "string", "description": "2-letter ISO country code, e.g. US, DE, GB."},
                    "year": {"type": "integer", "description": "Calendar year, e.g. 2026."},
                },
                "required": ["country_code", "year"],
            },
            get_public_holidays,
        ),
    )
}
