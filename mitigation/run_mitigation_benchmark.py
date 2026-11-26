# Modified by Cursor: run mitigation arms (base/structured/retrieval/combined) and write JSONL outputs.

from __future__ import annotations

import argparse
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from config import ARM_OUTPUT_PATHS, GENERATION_MODEL, MITIGATION_ARMS
from generation_schemas import BASELINE_RESPONSE_FORMAT, RETRIEVAL_RESPONSE_FORMAT
from nim_client import FORMAT_BY_ARM, call_nim_chat
from nim_rate_limiter import NimRateLimiter
from prompts_registry import ensure_registry
from retrieval import (
    build_retrieval_messages,
    build_retrieval_query,
    search_tavily,
    sources_to_json,
)
from structured_prompting import (
    build_baseline_messages,
    build_structured_messages,
    parse_baseline_generation,
    parse_retrieval_generation,
    parse_structured_generation,
)


def _iso_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_completed_prompt_ids(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    done: set[str] = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            pid = row.get("prompt_id")
            if pid is not None:
                done.add(str(pid))
    return done


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def make_record_shell(
    prompt_row: Mapping[str, Any],
    arm: str,
    *,
    retrieval_query: str | None = None,
    sources: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    return {
        "run_id": str(uuid.uuid4()),
        "prompt_id": str(prompt_row["prompt_id"]),
        "mitigation_arm": arm,
        "created_at": _iso_now(),
        "prompt_text": str(prompt_row["prompt_text"]),
        "prompt_type": str(prompt_row.get("prompt_type", "")),
        "task_type": str(prompt_row.get("task_type", "")),
        "domain": prompt_row.get("domain"),
        "language": prompt_row.get("language"),
        "domain_risk": prompt_row.get("domain_risk"),
        "nim_model": GENERATION_MODEL,
        "retrieval_query": retrieval_query,
        "sources": sources or [],
        "response_text": "",
        "abstained": False,
        "abstain_reason": None,
        "raw_json": {},
    }


def run_arm_for_prompt(
    arm: str,
    prompt_row: Mapping[str, Any],
    limiter: NimRateLimiter,
) -> dict[str, Any]:
    retrieval_query: str | None = None
    sources_json: list[dict[str, str]] = []
    sources = []

    if arm == "base":
        messages = build_baseline_messages(prompt_row)
        response_format = BASELINE_RESPONSE_FORMAT
        raw = call_nim_chat(messages, response_format=response_format)
        limiter.after_request()
        parsed = parse_baseline_generation(raw)
    elif arm == "structured":
        messages = build_structured_messages(prompt_row)
        response_format = FORMAT_BY_ARM["structured"]
        raw = call_nim_chat(messages, response_format=response_format)
        limiter.after_request()
        parsed = parse_structured_generation(raw)
    elif arm in ("retrieval", "combined"):
        retrieval_query = build_retrieval_query(prompt_row)
        sources = search_tavily(retrieval_query)
        sources_json = sources_to_json(sources)
        if arm == "retrieval":
            messages = build_retrieval_messages(prompt_row, sources)
            response_format = RETRIEVAL_RESPONSE_FORMAT
            raw = call_nim_chat(messages, response_format=response_format)
            limiter.after_request()
            parsed = parse_retrieval_generation(raw)
        else:
            from retrieval import format_context_block

            context = format_context_block(sources)
            messages = build_structured_messages(
                prompt_row,
                context_block=context,
                strict_retrieval=True,
            )
            response_format = FORMAT_BY_ARM["combined"]
            raw = call_nim_chat(messages, response_format=response_format)
            limiter.after_request()
            parsed = parse_structured_generation(raw)
    else:
        raise ValueError(f"Unknown arm: {arm}")

    record = make_record_shell(
        prompt_row,
        arm,
        retrieval_query=retrieval_query,
        sources=sources_json,
    )
    record.update(parsed)
    return record


def run_arm(
    arm: str,
    registry: list[dict[str, Any]],
    *,
    resume: bool,
    limit: int | None,
) -> int:
    out_path = ARM_OUTPUT_PATHS[arm]
    completed = load_completed_prompt_ids(out_path) if resume else set()
    if not resume and out_path.is_file():
        out_path.unlink()

    limiter = NimRateLimiter()
    n_written = 0
    for prompt_row in registry:
        pid = str(prompt_row["prompt_id"])
        if pid in completed:
            continue
        if limit is not None and n_written >= limit:
            break
        print(f"  [{arm}] {pid} ...")
        try:
            record = run_arm_for_prompt(arm, prompt_row, limiter)
        except Exception as exc:
            print(f"    FAILED: {exc}", file=sys.stderr)
            continue
        append_jsonl(out_path, record)
        n_written += 1
    print(f"Arm {arm}: wrote {n_written} row(s) -> {out_path.name}")
    return n_written


def main() -> int:
    parser = argparse.ArgumentParser(description="Run mitigation benchmark on unique prompts.")
    parser.add_argument(
        "--arm",
        choices=[*MITIGATION_ARMS, "all"],
        default="all",
        help="Mitigation arm to run.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip prompt_ids already in output JSONL.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Max new prompts per arm (for pilots).")
    parser.add_argument("--force-registry", action="store_true", help="Rebuild prompts registry from CSV.")
    args = parser.parse_args()

    if not GENERATION_MODEL:
        print("GENERATION_MODEL is not set.", file=sys.stderr)
        return 1

    registry = ensure_registry(force=args.force_registry)
    print(f"Loaded {len(registry)} unique prompt(s).")

    arms = list(MITIGATION_ARMS) if args.arm == "all" else [args.arm]
    for arm in arms:
        run_arm(arm, registry, resume=args.resume, limit=args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())