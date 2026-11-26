# Modified by Cursor: JSON schema response formats for mitigation generation arms.

from __future__ import annotations

from typing import Any

BASELINE_RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "baseline_answer",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "answer": {"type": "string"},
            },
            "required": ["answer"],
            "additionalProperties": False,
        },
    },
}

STRUCTURED_RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "structured_guarded_answer",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "abstain": {"type": "boolean"},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                "reasoning": {"type": "string"},
                "answer": {"type": ["string", "null"]},
                "abstain_reason": {"type": ["string", "null"]},
            },
            "required": ["abstain", "confidence", "reasoning", "answer", "abstain_reason"],
            "additionalProperties": False,
        },
    },
}

RETRIEVAL_RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "retrieval_grounded_answer",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "abstain": {"type": "boolean"},
                "answer": {"type": ["string", "null"]},
                "citations": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "abstain_reason": {"type": ["string", "null"]},
            },
            "required": ["abstain", "answer", "citations", "abstain_reason"],
            "additionalProperties": False,
        },
    },
}