# Modified by Cursor: paths, models, and API settings for CSE847 mitigation.

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = _ROOT / "data"
MITIGATION_DIR = _ROOT / "mitigation"

load_dotenv(_ROOT / ".env")

DATASET_CSV = DATA_DIR / "llm_hallucination_dataset_v1.csv"
PROMPTS_REGISTRY_PATH = DATA_DIR / "prompts_registry_v1.json"
JUDGE_CACHE_MITIGATION_PATH = DATA_DIR / "judge_cache_mitigation_v1.json"

ARM_OUTPUT_PATHS: dict[str, Path] = {
    "base": DATA_DIR / "mitigation_base_v1.jsonl",
    "structured": DATA_DIR / "mitigation_structured_v1.jsonl",
    "retrieval": DATA_DIR / "mitigation_retrieval_v1.jsonl",
    "combined": DATA_DIR / "mitigation_combined_v1.jsonl",
}

MITIGATION_ARMS = tuple(ARM_OUTPUT_PATHS.keys())

GENERATION_MODEL = os.getenv(
    "NIM_GENERATION_MODEL",
    "nvidia/nemotron-3-ultra-550b-a55b",
)
ROUTING_THRESHOLD = 0.7

NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")
API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
TAVILY_SEARCH_URL = "https://api.tavily.com/search"
TAVILY_MAX_RESULTS = int(os.getenv("TAVILY_MAX_RESULTS", "5"))
TAVILY_TIMEOUT_SEC = float(os.getenv("TAVILY_TIMEOUT_SEC", "30"))
MAX_SNIPPET_CHARS = 1500

REQUESTS_PER_BATCH = 40
BATCH_COOLDOWN_SEC = 61.0

REGISTRY_COLUMNS = (
    "prompt_id",
    "prompt_text",
    "prompt_type",
    "task_type",
    "domain",
    "language",
    "domain_risk",
)

EVAL_SUMMARY_CSV = DATA_DIR / "mitigation_eval_summary_v1.csv"