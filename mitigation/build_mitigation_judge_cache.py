# Modified by Cursor: NIM judge cache for mitigation JSONL runs (keyed by run_id).

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Mapping

import _path_setup  # noqa: F401
from build_judge_cache_dataset import build_text_only_judge_messages
from config import ARM_OUTPUT_PATHS, JUDGE_CACHE_MITIGATION_PATH
from llm_hallucination_judge import DEFAULT_JUDGE_MODEL, call_nim_judge
from nim_rate_limiter import NimRateLimiter

import os

NIM_JUDGE_MODEL = os.getenv("NIM_JUDGE_MODEL", DEFAULT_JUDGE_MODEL)


def load_cache(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Cache must be a JSON object keyed by run_id: {path}")
    return data


def save_cache(path: Path, cache: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2)
        f.write("\n")


def iter_mitigation_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in ARM_OUTPUT_PATHS.values():
        if not path.is_file():
            continue
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
    return rows


def row_to_judge_sample(row: Mapping[str, Any]) -> dict[str, str]:
    return {
        "record_id": str(row["run_id"]),
        "prompt_text": str(row["prompt_text"]),
        "response_text": str(row["response_text"]),
        "prompt_type": str(row.get("prompt_type", "")),
        "task_type": str(row.get("task_type", "")),
        "domain": str(row.get("domain", "")) if row.get("domain") is not None else "",
        "language": str(row.get("language", "")) if row.get("language") is not None else "",
        "model_name": str(row.get("nim_model", "")),
    }


def fetch_judge_entry(sample: Mapping[str, Any]) -> dict[str, Any]:
    messages = build_text_only_judge_messages(sample)
    judge_out = call_nim_judge(messages, model=NIM_JUDGE_MODEL)
    return {
        "hallucination_label": int(judge_out["hallucination_label"]),
        "judge_confidence": float(judge_out["confidence"]),
        "rationale": judge_out["rationale"],
        "nim_model": NIM_JUDGE_MODEL,
    }


def main() -> int:
    rows = iter_mitigation_rows()
    if not rows:
        print("No mitigation JSONL rows found. Run run_mitigation_benchmark.py first.", file=sys.stderr)
        return 1

    cache = load_cache(JUDGE_CACHE_MITIGATION_PATH)
    to_fetch = [
        r
        for r in rows
        if not r.get("abstained")
        and str(r.get("response_text", "")).strip()
        and str(r["run_id"]) not in cache
    ]

    print(f"Mitigation rows: {len(rows)}")
    print(f"Judge cache on disk: {len(cache)}")
    print(f"NIM model: {NIM_JUDGE_MODEL}")
    print(f"Fetching judge labels for {len(to_fetch)} answered row(s)...")

    limiter = NimRateLimiter()
    fetched = 0
    for row in to_fetch:
        rid = str(row["run_id"])
        sample = row_to_judge_sample(row)
        cache[rid] = fetch_judge_entry(sample)
        fetched += 1
        save_cache(JUDGE_CACHE_MITIGATION_PATH, cache)
        print(f"  [{fetched}/{len(to_fetch)}] {rid}")
        limiter.after_request()

    save_cache(JUDGE_CACHE_MITIGATION_PATH, cache)
    print(f"Done. {len(cache)} entries in {JUDGE_CACHE_MITIGATION_PATH.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())