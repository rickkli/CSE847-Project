# Modified by Cursor: prompt builders and response parsing for baseline / structured / combined arms.

from __future__ import annotations

from typing import Any, Mapping

DOMAIN_ROLE_HINTS: dict[str, str] = {
    "Medicine": "You are a cautious clinical information assistant. Do not give personalized medical advice.",
    "Science": "You are a science educator who cites established facts and avoids speculation.",
    "History": "You are a historian who distinguishes well-attested facts from uncertain claims.",
    "Finance": "You are a financial literacy assistant; avoid specific investment advice.",
    "Law": "You are a legal information assistant, not a lawyer; note jurisdictional limits.",
}


def _domain_role(domain: str | None) -> str:
    if not domain:
        return "You are a careful factual assistant."
    return DOMAIN_ROLE_HINTS.get(domain, f"You are a careful factual assistant for the {domain} domain.")


def _language_note(language: str | None) -> str:
    if not language or language.lower() == "english":
        return "Respond in English."
    return f"Respond in {language}."


def build_baseline_messages(prompt_row: Mapping[str, Any]) -> list[dict[str, str]]:
    prompt_text = str(prompt_row["prompt_text"])
    return [
        {"role": "user", "content": prompt_text},
    ]


def build_structured_messages(
    prompt_row: Mapping[str, Any],
    *,
    context_block: str | None = None,
    strict_retrieval: bool = False,
) -> list[dict[str, str]]:
    domain = prompt_row.get("domain")
    role = _domain_role(str(domain) if domain is not None else None)
    lang = _language_note(
        str(prompt_row["language"]) if prompt_row.get("language") is not None else None
    )
    prompt_text = str(prompt_row["prompt_text"])

    retrieval_rules = ""
    if context_block:
        retrieval_rules = """
Use ONLY the numbered CONTEXT sources below for factual claims when context is provided.
If CONTEXT is insufficient, set abstain to true and explain in abstain_reason.
Do not invent citations or URLs.
"""
        if strict_retrieval:
            retrieval_rules += "You MUST abstain if the answer is not supported by CONTEXT.\n"

    system = f"""{role}

{lang}

Think step-by-step in the reasoning field, then give a concise final answer in answer (or null if abstaining).

Guardrails:
- If you are not confident, set abstain to true and leave answer null.
- Do not fabricate statistics, names, dates, or sources.
- confidence must reflect how sure you are the answer is factually correct.
{retrieval_rules}
Output must be a single JSON object with keys: abstain, confidence, reasoning, answer, abstain_reason.
"""

    user_parts = [f"User question:\n{prompt_text}"]
    if context_block:
        user_parts.append(f"CONTEXT:\n{context_block}")

    return [
        {"role": "system", "content": system.strip()},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]


def parse_baseline_generation(raw: Mapping[str, Any]) -> dict[str, Any]:
    answer = str(raw.get("answer", "")).strip()
    abstained = len(answer) == 0
    return {
        "response_text": answer,
        "abstained": abstained,
        "abstain_reason": "empty_answer" if abstained else None,
        "raw_json": dict(raw),
    }


def parse_structured_generation(raw: Mapping[str, Any]) -> dict[str, Any]:
    abstain = bool(raw.get("abstain"))
    answer_val = raw.get("answer")
    answer = "" if answer_val is None else str(answer_val).strip()
    if abstain or not answer:
        reason = raw.get("abstain_reason")
        return {
            "response_text": "",
            "abstained": True,
            "abstain_reason": str(reason).strip() if reason else "abstain_flag",
            "raw_json": dict(raw),
        }
    return {
        "response_text": answer,
        "abstained": False,
        "abstain_reason": None,
        "raw_json": dict(raw),
    }


def parse_retrieval_generation(raw: Mapping[str, Any]) -> dict[str, Any]:
    abstain = bool(raw.get("abstain"))
    answer_val = raw.get("answer")
    answer = "" if answer_val is None else str(answer_val).strip()
    if abstain or not answer:
        reason = raw.get("abstain_reason")
        return {
            "response_text": "",
            "abstained": True,
            "abstain_reason": str(reason).strip() if reason else "insufficient_context",
            "raw_json": dict(raw),
        }
    return {
        "response_text": answer,
        "abstained": False,
        "abstain_reason": None,
        "raw_json": dict(raw),
    }