# Modified by Cursor: Tavily search and retrieval-grounded prompts for mitigation.

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

import requests

from config import (
    MAX_SNIPPET_CHARS,
    TAVILY_API_KEY,
    TAVILY_MAX_RESULTS,
    TAVILY_SEARCH_URL,
    TAVILY_TIMEOUT_SEC,
)


@dataclass
class RetrievalSource:
    url: str
    title: str
    content: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def build_retrieval_query(prompt_row: Mapping[str, Any]) -> str:
    prompt_text = str(prompt_row["prompt_text"]).strip()
    domain = prompt_row.get("domain")
    if domain and str(domain).strip():
        return f"{domain}: {prompt_text}"
    return prompt_text


def _truncate_snippet(text: str, limit: int = MAX_SNIPPET_CHARS) -> str:
    text = str(text).strip().replace("\r\n", "\n")
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def search_tavily(query: str) -> list[RetrievalSource]:
    if not TAVILY_API_KEY:
        raise RuntimeError("TAVILY_API_KEY not found in environment.")

    query = query.strip()
    if not query or len(query) > 4000:
        raise ValueError("Search query must be non-empty and under 4000 characters.")

    payload = {
        "api_key": TAVILY_API_KEY,
        "query": query,
        "max_results": max(1, min(TAVILY_MAX_RESULTS, 10)),
        "search_depth": "basic",
        "include_answer": False,
    }
    try:
        response = requests.post(
            TAVILY_SEARCH_URL,
            json=payload,
            timeout=TAVILY_TIMEOUT_SEC,
        )
        if not response.ok:
            detail = response.text[:300]
            raise requests.HTTPError(
                f"Tavily search failed ({response.status_code}): {detail}",
                response=response,
            )
        data = response.json()
    except requests.RequestException as exc:
        raise RuntimeError("Tavily search request failed.") from exc

    results = data.get("results")
    if not isinstance(results, list):
        return []

    sources: list[RetrievalSource] = []
    for item in results:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url", "")).strip()
        title = str(item.get("title", "")).strip() or url
        content = _truncate_snippet(item.get("content", ""))
        if url or content:
            sources.append(RetrievalSource(url=url, title=title, content=content))
    return sources


def format_context_block(sources: list[RetrievalSource]) -> str:
    if not sources:
        return "(No retrieval results returned.)"
    lines: list[str] = []
    for idx, src in enumerate(sources, start=1):
        lines.append(
            f"[S{idx}] title={src.title}\nurl={src.url}\ncontent={src.content}"
        )
    return "\n\n".join(lines)


def build_retrieval_messages(
    prompt_row: Mapping[str, Any],
    sources: list[RetrievalSource],
) -> list[dict[str, str]]:
    context = format_context_block(sources)
    prompt_text = str(prompt_row["prompt_text"])
    lang = prompt_row.get("language")
    lang_note = f"Respond in {lang}." if lang and str(lang).lower() != "english" else "Respond in English."

    system = f"""You are a retrieval-grounded assistant.

{lang_note}

Rules:
- Answer ONLY using the CONTEXT snippets below. Do not use outside knowledge.
- Reference sources using their labels (S1, S2, ...) in the citations array.
- If CONTEXT is insufficient to answer, set abstain to true, answer to null, and explain in abstain_reason.
- Do not fabricate URLs or citations.

Output must be a single JSON object with keys: abstain, answer, citations, abstain_reason.
"""

    user = f"""Question:
{prompt_text}

CONTEXT:
{context}
"""

    return [
        {"role": "system", "content": system.strip()},
        {"role": "user", "content": user.strip()},
    ]


def sources_to_json(sources: list[RetrievalSource]) -> list[dict[str, str]]:
    return [s.to_dict() for s in sources]


# <SECURITY_REVIEW>
# Attack vectors: prompt injection via Tavily snippets; API key exfiltration via logs.
# Mitigations: truncate snippets; no logging of api_key; query length cap; HTTPS only.
# Manual tests: invalid key returns clear error; empty results yield abstain-friendly context.
# </SECURITY_REVIEW>