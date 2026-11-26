# Modified by Cursor: build unique prompt registry from v1 hallucination CSV.

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from config import DATASET_CSV, PROMPTS_REGISTRY_PATH, REGISTRY_COLUMNS


def load_prompts_registry(path: Path | None = None) -> list[dict[str, Any]]:
    path = path or PROMPTS_REGISTRY_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Prompt registry not found: {path}")
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Registry must be a JSON array: {path}")
    return data


def build_registry_from_csv(csv_path: Path = DATASET_CSV) -> list[dict[str, Any]]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    missing = [c for c in REGISTRY_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing columns: {missing}")

    # One row per unique prompt_text (~53 prompts); prompt_id varies across v1 model rows.
    deduped = df.drop_duplicates(subset=["prompt_text"], keep="first")
    rows: list[dict[str, Any]] = []
    for _, row in deduped.iterrows():
        entry = {col: (None if pd.isna(row[col]) else row[col]) for col in REGISTRY_COLUMNS}
        entry["prompt_id"] = str(entry["prompt_id"])
        entry["prompt_text"] = str(entry["prompt_text"])
        for col in ("prompt_type", "task_type", "domain", "language", "domain_risk"):
            if entry[col] is not None:
                entry[col] = str(entry[col])
        rows.append(entry)
    rows.sort(key=lambda r: r["prompt_id"])
    return rows


def write_registry(
    rows: list[dict[str, Any]],
    path: Path = PROMPTS_REGISTRY_PATH,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
        f.write("\n")


def ensure_registry(
    csv_path: Path = DATASET_CSV,
    out_path: Path = PROMPTS_REGISTRY_PATH,
    *,
    force: bool = False,
) -> list[dict[str, Any]]:
    if out_path.is_file() and not force:
        return load_prompts_registry(out_path)
    rows = build_registry_from_csv(csv_path)
    write_registry(rows, out_path)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Build prompts_registry_v1.json from v1 CSV.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing registry.")
    args = parser.parse_args()
    try:
        rows = ensure_registry(force=args.force)
    except (FileNotFoundError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"Wrote {len(rows)} unique prompt(s) to {PROMPTS_REGISTRY_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())