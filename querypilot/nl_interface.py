"""Natural-language request parsing with an offline regex fallback."""

from __future__ import annotations

from contextvars import ContextVar
import json
import os
import re
from typing import Any

_DEFAULT_MODEL = "gemini-3.5-flash-lite"
_DEFAULT_MEMORY_BUDGET_MB = 512.0
_DEFAULT_OPTIMIZE_FOR = "latency"
_LAST_PARSER_USED: ContextVar[str] = ContextVar(
    "querypilot_last_parser_used",
    default="offline-regex",
)
_SYSTEM_PROMPT = """
Convert the user's join request into a JSON object.
Return ONLY raw JSON with no Markdown, commentary, or code fences.
Use exactly this schema:
{
  "file_a": str,
  "file_b": str,
  "join_column": str,
  "memory_budget_mb": float,
  "optimize_for": "latency" | "throughput"
}
When memory is unspecified, use 512 for memory_budget_mb.
Interpret "low memory" as 128 for memory_budget_mb.
When the optimization goal is unspecified, use "latency" for optimize_for.
Do not invent file names or a join column.
""".strip()

_CSV_PATTERN = re.compile(
    r"""(?ix)
    (?:
        ["']([^"'\r\n]+?\.csv)["']
        |
        ([\w./\\-]+\.csv)
    )
    """
)
_JOIN_COLUMN_PATTERN = re.compile(
    r"\bon\s+[`\"']?([A-Za-z_][A-Za-z0-9_]*)[`\"']?",
    re.IGNORECASE,
)
_MEMORY_MB_PATTERN = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(?:mb|megabytes?)\b",
    re.IGNORECASE,
)


def _strip_json_fences(response_text: str) -> str:
    cleaned = response_text.strip()
    opening_fence = re.match(r"^```(?:json)?\s*", cleaned, re.IGNORECASE)
    if opening_fence:
        cleaned = cleaned[opening_fence.end() :]
        cleaned = re.sub(r"\s*```\s*$", "", cleaned)
    return cleaned.strip()


def _validate_request(payload: Any) -> dict[str, str | float]:
    if not isinstance(payload, dict):
        raise ValueError("Gemini response must be a JSON object")

    normalized = dict(payload)
    normalized.setdefault("memory_budget_mb", _DEFAULT_MEMORY_BUDGET_MB)
    normalized.setdefault("optimize_for", _DEFAULT_OPTIMIZE_FOR)

    for key in ("file_a", "file_b", "join_column"):
        value = normalized.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must be a non-empty string")
        normalized[key] = value.strip()

    memory_budget = normalized["memory_budget_mb"]
    if isinstance(memory_budget, bool) or not isinstance(memory_budget, (int, float)):
        raise ValueError("memory_budget_mb must be a number")
    if memory_budget < 0:
        raise ValueError("memory_budget_mb must be non-negative")

    optimize_for = normalized["optimize_for"]
    if optimize_for not in ("latency", "throughput"):
        raise ValueError("optimize_for must be 'latency' or 'throughput'")

    return {
        "file_a": normalized["file_a"],
        "file_b": normalized["file_b"],
        "join_column": normalized["join_column"],
        "memory_budget_mb": float(memory_budget),
        "optimize_for": optimize_for,
    }


def _gemini_response(text: str, api_key: str) -> str:
    # Lazy import is intentional: regex-only/offline use needs no SDK installed.
    from google import genai

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL", _DEFAULT_MODEL),
        contents=text,
        config={
            "system_instruction": _SYSTEM_PROMPT,
            "response_mime_type": "application/json",
        },
    )
    if not isinstance(response.text, str):
        raise ValueError("Gemini returned no text")
    return response.text


def parse_request(text: str) -> dict[str, str | float]:
    """Parse a join request with Gemini, falling back to local regex parsing."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        _LAST_PARSER_USED.set("offline-regex")
        return regex_parse(text)

    for _ in range(2):
        try:
            response_text = _gemini_response(text, api_key)
            payload = json.loads(_strip_json_fences(response_text))
            request = _validate_request(payload)
            _LAST_PARSER_USED.set("gemini")
            return request
        except (ImportError, json.JSONDecodeError, TypeError, ValueError, RuntimeError):
            continue
        except Exception:
            # SDK transport and service exceptions do not share one stable base
            # class, so unexpected call failures also use the offline parser.
            continue

    _LAST_PARSER_USED.set("offline-regex")
    return regex_parse(text)


def get_last_parser_used() -> str:
    """Return the parser source used by the latest call in this context."""
    return _LAST_PARSER_USED.get()


def regex_parse(text: str) -> dict[str, str | float]:
    """Extract a best-effort join request without network access."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    filenames = []
    for match in _CSV_PATTERN.finditer(text):
        filename = (match.group(1) or match.group(2)).strip()
        filenames.append(filename)

    column_match = _JOIN_COLUMN_PATTERN.search(text)
    memory_match = _MEMORY_MB_PATTERN.search(text)
    lowered = text.lower()

    if memory_match:
        memory_budget_mb = float(memory_match.group(1))
    elif re.search(r"\blow[-\s]+memory\b", lowered):
        memory_budget_mb = 128.0
    else:
        memory_budget_mb = _DEFAULT_MEMORY_BUDGET_MB

    if re.search(r"\b(?:throughput|batch)\b", lowered):
        optimize_for = "throughput"
    else:
        optimize_for = _DEFAULT_OPTIMIZE_FOR

    return {
        "file_a": filenames[0] if filenames else "",
        "file_b": filenames[1] if len(filenames) > 1 else "",
        "join_column": column_match.group(1) if column_match else "",
        "memory_budget_mb": memory_budget_mb,
        "optimize_for": optimize_for,
    }
