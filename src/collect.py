"""
Download BFCL-V3 multi-turn test cases and run inference via AWS Bedrock.

Usage:
    # Download test cases only
    python src/collect.py --download-only

    # Run strong model (Claude Sonnet)
    python src/collect.py --role strong

    # Run weak model (Llama-3-8B)
    python src/collect.py --role weak

    # Dry run on first N test cases
    python src/collect.py --role strong --limit 10
"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import boto3
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

ROOT = Path(__file__).parent.parent
DATA_RAW = ROOT / "data" / "raw"
TRAJ_STRONG = ROOT / "data" / "trajectories" / "successful"
TRAJ_WEAK = ROOT / "data" / "trajectories" / "organic_failures"

STRONG_MODEL_ID = os.getenv("STRONG_MODEL_ID", "anthropic.claude-sonnet-4-5-20251001-v1:0")
WEAK_MODEL_ID = os.getenv("WEAK_MODEL_ID", "meta.llama3-8b-instruct-v1:0")
AWS_REGION = os.getenv("AWS_DEFAULT_REGION", "us-east-1")

TEST_CASE_FILE = DATA_RAW / "BFCL_v3_multi_turn_base.json"

MAX_RETRIES = 3
RETRY_DELAY = 5  # seconds


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

def download_test_cases() -> None:
    """Download BFCL-V3 multi-turn test cases from HuggingFace (test cases only)."""
    from datasets import load_dataset as hf_load  # type: ignore

    DATA_RAW.mkdir(parents=True, exist_ok=True)
    print("Downloading BFCL-V3 multi-turn test cases from HuggingFace...")
    ds = hf_load(
        "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
        split="train",
        trust_remote_code=True,
    )
    multi_turn = [r for r in ds if "multi_turn_base" in r.get("id", "")]
    if not multi_turn:
        # Fallback: keep all records if filter returns nothing (schema may differ)
        print("  Note: ID filter returned 0 records; saving full dataset.")
        multi_turn = list(ds)

    with open(TEST_CASE_FILE, "w") as f:
        for record in multi_turn:
            f.write(json.dumps(dict(record)) + "\n")

    print(f"  Saved {len(multi_turn)} test cases to {TEST_CASE_FILE}")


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
# Bedrock inference
# ---------------------------------------------------------------------------

def build_bedrock_client() -> boto3.client:
    return boto3.client("bedrock-runtime", region_name=AWS_REGION)


def format_messages_for_model(test_case: dict, model_id: str) -> list[dict]:
    """Convert BFCL test case question turns into Bedrock message format."""
    messages = []
    for turn_group in test_case.get("question", []):
        for msg in turn_group:
            messages.append({"role": msg["role"], "content": msg["content"]})
    return messages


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


def invoke_bedrock(
    client: boto3.client,
    model_id: str,
    messages: list[dict],
    system_prompt: str,
    temperature: float = 0.0,
) -> str:
    """Call Bedrock converse API with retry logic. Returns raw text response."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.converse(
                modelId=model_id,
                messages=messages,
                system=[{"text": system_prompt}],
                inferenceConfig={"temperature": temperature, "maxTokens": 2048},
            )
            content = response["output"]["message"]["content"]
            return " ".join(block.get("text", "") for block in content if "text" in block)
        except Exception as e:
            if attempt == MAX_RETRIES:
                raise
            print(f"  Attempt {attempt} failed ({e}), retrying in {RETRY_DELAY}s...")
            time.sleep(RETRY_DELAY)
    return ""  # unreachable


# ---------------------------------------------------------------------------
# Collect
# ---------------------------------------------------------------------------

def collect(role: str, limit: int | None, temperature: float = 0.0) -> None:
    model_id = STRONG_MODEL_ID if role == "strong" else WEAK_MODEL_ID
    out_dir = TRAJ_STRONG if role == "strong" else TRAJ_WEAK
    out_dir.mkdir(parents=True, exist_ok=True)

    test_cases = load_test_cases(limit)
    client = build_bedrock_client()

    print(f"Running {role} model ({model_id}) on {len(test_cases)} test cases...")

    for tc in tqdm(test_cases):
        tc_id = tc.get("id", "unknown")
        out_file = out_dir / f"{tc_id}.json"
        if out_file.exists():
            continue  # resume support

        system_prompt = build_system_prompt(tc)
        all_turns_raw: list[str] = []
        messages = []

        for turn_group in tc.get("question", []):
            for msg in turn_group:
                messages.append({"role": msg["role"], "content": msg["content"]})

            # Only call model on turns that end with a user message
            if messages and messages[-1]["role"] == "user":
                raw = invoke_bedrock(client, model_id, messages, system_prompt, temperature)
                all_turns_raw.append(raw)
                messages.append({"role": "assistant", "content": raw})

        record = {
            "id": tc_id,
            "model": model_id,
            "role": role,
            "temperature": temperature,
            "collection_timestamp": datetime.now(timezone.utc).isoformat(),
            "test_case": tc,
            "turn_responses": all_turns_raw,
        }
        with open(out_file, "w") as f:
            json.dump(record, f)

    print(f"Done. Results in {out_dir}/")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Collect BFCL trajectories via AWS Bedrock")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--download-only", action="store_true", help="Download test cases and exit")
    group.add_argument("--role", choices=["strong", "weak"], help="Which model to run")
    parser.add_argument("--limit", type=int, default=None, help="Only process first N test cases")
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    if args.download_only:
        download_test_cases()
    else:
        collect(args.role, args.limit, args.temperature)


if __name__ == "__main__":
    main()
