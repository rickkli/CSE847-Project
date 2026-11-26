# Modified by Cursor: NIM chat completions for mitigation generation (non-judge schemas).

from __future__ import annotations

import json
import re
import time
from typing import Any

import requests

import _path_setup  # noqa: F401
from config import API_URL, GENERATION_MODEL, NVIDIA_API_KEY
from llm_hallucination_judge import _message_text

from generation_schemas import (
    BASELINE_RESPONSE_FORMAT,
    RETRIEVAL_RESPONSE_FORMAT,
    STRUCTURED_RESPONSE_FORMAT,
)


def _extract_balanced_json_object(text: str, start: int) -> str | None:
    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    return None


def extract_json_object_string(text: str) -> str:
    text = text.strip()
    if not text:
        raise ValueError("No JSON object found in the response string.")

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced.group(1).strip()

    for start in (idx for idx, ch in enumerate(text) if ch == "{"):
        candidate = _extract_balanced_json_object(text, start)
        if candidate:
            return candidate

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        return match.group(0)
    raise ValueError("No JSON object found in the response string.")


def parse_generation_json(text: str) -> dict[str, Any]:
    raw = extract_json_object_string(text)
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("Generation output must be a JSON object.")
    return data


def call_nim_chat(
    messages: list[dict[str, str]],
    *,
    response_format: dict[str, Any],
    model: str | None = None,
    api_key: str | None = None,
    temperature: float = 0.3,
    max_tokens: int = 2048,
    max_retries: int = 3,
    retry_delay_sec: float = 2.0,
) -> dict[str, Any]:
    key = api_key or NVIDIA_API_KEY
    if not key:
        raise RuntimeError("NVIDIA_API_KEY not found in environment.")

    model_name = model or GENERATION_MODEL
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    attempt_messages = list(messages)
    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            payload: dict[str, Any] = {
                "model": model_name,
                "messages": attempt_messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "response_format": response_format,
            }
            response = requests.post(API_URL, headers=headers, json=payload, timeout=120)
            if not response.ok:
                detail = response.text[:500]
                raise requests.HTTPError(
                    f"{response.status_code} for model {model_name!r}: {detail}",
                    response=response,
                )
            result = response.json()
            message = result.get("choices", [{}])[0].get("message", {})
            content = _message_text(message)
            if not content:
                raise ValueError("Model returned an empty response.")
            return parse_generation_json(content)
        except (json.JSONDecodeError, ValueError, requests.RequestException) as exc:
            last_error = exc
            attempt_messages = messages + [
                {
                    "role": "user",
                    "content": (
                        "Your previous answer was not valid JSON. "
                        "Reply with ONLY a single JSON object matching the requested schema."
                    ),
                }
            ]
            if attempt + 1 < max_retries:
                time.sleep(retry_delay_sec * (attempt + 1))
            continue
    assert last_error is not None
    raise last_error


FORMAT_BY_ARM = {
    "base": BASELINE_RESPONSE_FORMAT,
    "structured": STRUCTURED_RESPONSE_FORMAT,
    "retrieval": RETRIEVAL_RESPONSE_FORMAT,
    "combined": STRUCTURED_RESPONSE_FORMAT,
}