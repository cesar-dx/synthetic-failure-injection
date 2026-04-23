"""
Download BFCL-V3 multi-turn test cases and run inference.

Usage:
    python src/collect.py --download-only          # download test cases only
    python src/collect.py --role strong             # run strong model (Claude Sonnet)
    python src/collect.py --role weak               # run weak model (Claude Haiku)
    python src/collect.py --role strong --limit 5   # dry run
"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

ROOT = Path(__file__).parent.parent
DATA_RAW = ROOT / "data" / "raw"
TRAJ_STRONG = ROOT / "data" / "trajectories" / "successful"
TRAJ_WEAK = ROOT / "data" / "trajectories" / "organic_failures"

ANTHROPIC_STRONG_MODEL = os.getenv("ANTHROPIC_STRONG_MODEL", "claude-sonnet-4-5-20250929")
ANTHROPIC_WEAK_MODEL = os.getenv("ANTHROPIC_WEAK_MODEL", "claude-haiku-4-5-20251001")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

TEST_CASE_FILE = DATA_RAW / "BFCL_v3_multi_turn_base.json"

MAX_RETRIES = 3
RETRY_DELAY = 5  # seconds


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

def download_test_cases() -> None:
    """Download BFCL-V3 multi-turn base test cases directly from HuggingFace."""
    import urllib.request

    DATA_RAW.mkdir(parents=True, exist_ok=True)
    url = (
        "https://huggingface.co/datasets/gorilla-llm/"
        "Berkeley-Function-Calling-Leaderboard/resolve/main/BFCL_v3_multi_turn_base.json"
    )
    print("Downloading BFCL_v3_multi_turn_base.json from HuggingFace...")
    urllib.request.urlretrieve(url, TEST_CASE_FILE)
    count = sum(1 for line in open(TEST_CASE_FILE) if line.strip())
    print(f"  Saved {count} test cases to {TEST_CASE_FILE}")


def load_test_cases(limit: int | None = None) -> list[dict]:
    if not TEST_CASE_FILE.exists():
        raise FileNotFoundError(
            f"Test cases not found at {TEST_CASE_FILE}. Run with --download-only first."
        )
    cases = []
    with open(TEST_CASE_FILE) as f:
        for line in f:
            line = line.strip()
            if line:
                cases.append(json.loads(line))
    if limit:
        cases = cases[:limit]
    print(f"Loaded {len(cases)} test cases.")
    return cases


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def build_system_prompt(test_case: dict) -> str:
    functions = test_case.get("function", [])
    tool_desc = json.dumps(functions, indent=2)
    initial = test_case.get("initial_config", {})
    return (
        "You are a helpful assistant with access to the following tools.\n"
        "When you need to call a tool, respond with a JSON object: "
        '{"name": "<tool_name>", "arguments": {<args>}}.\n\n'
        f"Available tools:\n{tool_desc}\n\n"
        f"Initial state:\n{json.dumps(initial, indent=2)}"
    )


def _write_trajectory(out_dir: Path, tc_id: str, model: str, role: str,
                      temperature: float, test_case: dict, turn_responses: list[str]) -> None:
    record = {
        "id": tc_id,
        "model": model,
        "role": role,
        "temperature": temperature,
        "collection_timestamp": datetime.now(timezone.utc).isoformat(),
        "test_case": test_case,
        "turn_responses": turn_responses,
    }
    with open(out_dir / f"{tc_id}.json", "w") as f:
        json.dump(record, f)


# ---------------------------------------------------------------------------
# Anthropic API inference
# ---------------------------------------------------------------------------

def _invoke_anthropic(client: object, model: str, messages: list[dict],
                      system_prompt: str, temperature: float = 0.0) -> str:
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.messages.create(  # type: ignore[attr-defined]
                model=model,
                max_tokens=2048,
                temperature=temperature,
                system=system_prompt,
                messages=messages,
            )
            return response.content[0].text
        except Exception as e:
            if attempt == MAX_RETRIES:
                raise
            print(f"  Attempt {attempt} failed ({e}), retrying in {RETRY_DELAY}s...")
            time.sleep(RETRY_DELAY)
    return ""  # unreachable


def collect_anthropic(role: str, limit: int | None, temperature: float = 0.0) -> None:
    try:
        import anthropic
    except ImportError:
        raise ImportError("Run: pip install anthropic")

    if not ANTHROPIC_API_KEY:
        raise ValueError("ANTHROPIC_API_KEY is not set in .env")

    model = ANTHROPIC_STRONG_MODEL if role == "strong" else ANTHROPIC_WEAK_MODEL
    out_dir = TRAJ_STRONG if role == "strong" else TRAJ_WEAK
    out_dir.mkdir(parents=True, exist_ok=True)

    test_cases = load_test_cases(limit)
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    print(f"Running {role} model ({model}) via Anthropic API on {len(test_cases)} test cases...")

    for tc in tqdm(test_cases):
        tc_id = tc.get("id", "unknown")
        out_file = out_dir / f"{tc_id}.json"
        if out_file.exists():
            continue  # resume support

        system_prompt = build_system_prompt(tc)
        all_turns_raw: list[str] = []
        messages: list[dict] = []

        for turn_group in tc.get("question", []):
            for msg in turn_group:
                messages.append({"role": msg["role"], "content": msg["content"]})

            if messages and messages[-1]["role"] == "user":
                raw = _invoke_anthropic(client, model, messages, system_prompt, temperature)
                all_turns_raw.append(raw)
                messages.append({"role": "assistant", "content": raw})

        _write_trajectory(out_dir, tc_id, model, role, temperature, tc, all_turns_raw)

    print(f"Done. Results in {out_dir}/")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Collect BFCL trajectories")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--download-only", action="store_true", help="Download test cases and exit")
    group.add_argument("--role", choices=["strong", "weak"], help="Which model role to run")
    parser.add_argument("--limit", type=int, default=None, help="Only process first N test cases")
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    if args.download_only:
        download_test_cases()
    else:
        collect_anthropic(args.role, args.limit, args.temperature)


if __name__ == "__main__":
    main()
