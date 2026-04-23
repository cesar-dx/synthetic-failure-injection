"""
Download BFCL-V3 multi-turn test cases and run inference.

Usage:
    # Download test cases only
    python src/collect.py --download-only

    # Anthropic API (recommended — set ANTHROPIC_API_KEY in .env)
    python src/collect.py --role strong --provider anthropic
    python src/collect.py --role weak   --provider anthropic
    python src/collect.py --role strong --provider anthropic --limit 5   # dry run

    # AWS Bedrock on-demand (requires active quotas)
    python src/collect.py --role strong
    python src/collect.py --role strong --limit 10

    # AWS Bedrock batch inference (requires S3_BUCKET + BEDROCK_ROLE_ARN in .env)
    python src/collect.py --role strong --batch
    python src/collect.py --role strong --batch --limit 10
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

STRONG_MODEL_ID = os.getenv("STRONG_MODEL_ID", "us.anthropic.claude-sonnet-4-5-20250929-v1:0")
WEAK_MODEL_ID = os.getenv("WEAK_MODEL_ID", "us.anthropic.claude-haiku-4-5-20251001-v1:0")
ANTHROPIC_STRONG_MODEL = os.getenv("ANTHROPIC_STRONG_MODEL", "claude-sonnet-4-5-20250929")
ANTHROPIC_WEAK_MODEL = os.getenv("ANTHROPIC_WEAK_MODEL", "claude-haiku-4-5-20251001")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
AWS_REGION = os.getenv("AWS_DEFAULT_REGION", "us-east-1")
S3_BUCKET = os.getenv("S3_BUCKET", "")
BEDROCK_ROLE_ARN = os.getenv("BEDROCK_ROLE_ARN", "")

TEST_CASE_FILE = DATA_RAW / "BFCL_v3_multi_turn_base.json"

MAX_RETRIES = 3
RETRY_DELAY = 5  # seconds
BATCH_POLL_INTERVAL = 60  # seconds between job status checks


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
# Bedrock on-demand inference
# ---------------------------------------------------------------------------

def _invoke_bedrock(client: object, model_id: str, messages: list[dict],
                    system_prompt: str, temperature: float = 0.0) -> str:
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.converse(  # type: ignore[attr-defined]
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


def collect_bedrock(role: str, limit: int | None, temperature: float = 0.0) -> None:
    import boto3

    model_id = STRONG_MODEL_ID if role == "strong" else WEAK_MODEL_ID
    out_dir = TRAJ_STRONG if role == "strong" else TRAJ_WEAK
    out_dir.mkdir(parents=True, exist_ok=True)

    test_cases = load_test_cases(limit)
    client = boto3.client("bedrock-runtime", region_name=AWS_REGION)

    print(f"Running {role} model ({model_id}) via Bedrock on {len(test_cases)} test cases...")

    for tc in tqdm(test_cases):
        tc_id = tc.get("id", "unknown")
        out_file = out_dir / f"{tc_id}.json"
        if out_file.exists():
            continue

        system_prompt = build_system_prompt(tc)
        all_turns_raw: list[str] = []
        messages: list[dict] = []

        for turn_group in tc.get("question", []):
            for msg in turn_group:
                content = msg["content"]
                if isinstance(content, str):
                    content = [{"text": content}]
                messages.append({"role": msg["role"], "content": content})

            if messages and messages[-1]["role"] == "user":
                raw = _invoke_bedrock(client, model_id, messages, system_prompt, temperature)
                all_turns_raw.append(raw)
                messages.append({"role": "assistant", "content": [{"text": raw}]})

        _write_trajectory(out_dir, tc_id, model_id, role, temperature, tc, all_turns_raw)

    print(f"Done. Results in {out_dir}/")


# ---------------------------------------------------------------------------
# Bedrock batch inference (turn-by-turn)
# ---------------------------------------------------------------------------

def _batch_record_for_claude(record_id: str, messages: list[dict], system_prompt: str) -> dict:
    return {
        "recordId": record_id,
        "modelInput": {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 2048,
            "temperature": 0.0,
            "system": system_prompt,
            "messages": messages,
        },
    }


def _upload_jsonl_to_s3(s3: object, lines: list[dict], s3_key: str) -> str:
    body = "\n".join(json.dumps(l) for l in lines)
    s3.put_object(Bucket=S3_BUCKET, Key=s3_key, Body=body.encode())  # type: ignore[attr-defined]
    return f"s3://{S3_BUCKET}/{s3_key}"


def _submit_batch_job(bedrock: object, job_name: str, model_id: str,
                      input_uri: str, output_prefix: str) -> str:
    response = bedrock.create_model_invocation_job(  # type: ignore[attr-defined]
        jobName=job_name,
        modelId=model_id,
        inputDataConfig={"s3InputDataConfig": {"s3Uri": input_uri, "s3InputFormat": "JSONL"}},
        outputDataConfig={"s3OutputDataConfig": {"s3Uri": f"s3://{S3_BUCKET}/{output_prefix}"}},
        roleArn=BEDROCK_ROLE_ARN,
    )
    return response["jobArn"]


def _wait_for_batch_job(bedrock: object, job_arn: str, job_name: str) -> None:
    print(f"  Waiting for batch job {job_name}...", flush=True)
    while True:
        resp = bedrock.get_model_invocation_job(jobIdentifier=job_arn)  # type: ignore[attr-defined]
        status = resp["status"]
        if status == "Completed":
            print(f"  Job {job_name} completed.")
            return
        if status in ("Failed", "Stopped", "PartiallyCompleted"):
            raise RuntimeError(f"Batch job {job_name} ended with status {status}: {resp.get('message')}")
        print(f"  Status: {status} — checking again in {BATCH_POLL_INTERVAL}s...")
        time.sleep(BATCH_POLL_INTERVAL)


def _download_batch_output(s3: object, output_prefix: str) -> dict[str, str]:
    paginator = s3.get_paginator("list_objects_v2")  # type: ignore[attr-defined]
    results: dict[str, str] = {}
    for page in paginator.paginate(Bucket=S3_BUCKET, Prefix=output_prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if not key.endswith(".jsonl"):
                continue
            body = s3.get_object(Bucket=S3_BUCKET, Key=key)["Body"].read().decode()  # type: ignore[attr-defined]
            for line in body.splitlines():
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                record_id = record["recordId"]
                content = record.get("modelOutput", {}).get("content", [])
                results[record_id] = " ".join(b.get("text", "") for b in content if "text" in b)
    return results


def collect_batch(role: str, limit: int | None) -> None:
    import boto3

    if not S3_BUCKET:
        raise ValueError("S3_BUCKET is not set in .env")
    if not BEDROCK_ROLE_ARN:
        raise ValueError("BEDROCK_ROLE_ARN is not set in .env")

    model_id = STRONG_MODEL_ID if role == "strong" else WEAK_MODEL_ID
    out_dir = TRAJ_STRONG if role == "strong" else TRAJ_WEAK
    out_dir.mkdir(parents=True, exist_ok=True)

    test_cases = load_test_cases(limit)
    s3 = boto3.client("s3", region_name=AWS_REGION)
    bedrock = boto3.client("bedrock", region_name=AWS_REGION)

    conversation_state: dict[str, dict] = {
        tc.get("id", "unknown"): {
            "messages": [], "turn_responses": [],
            "system": build_system_prompt(tc), "test_case": tc,
        }
        for tc in test_cases
    }

    max_turns = max(len(tc.get("question", [])) for tc in test_cases)
    print(f"Batch mode: {len(test_cases)} test cases, up to {max_turns} turns, model={model_id}")

    for turn_idx in range(max_turns):
        batch_records = []
        for tc in test_cases:
            tc_id = tc.get("id", "unknown")
            question_turns = tc.get("question", [])
            if turn_idx >= len(question_turns):
                continue
            state = conversation_state[tc_id]
            for msg in question_turns[turn_idx]:
                state["messages"].append({"role": msg["role"], "content": msg["content"]})
            if state["messages"] and state["messages"][-1]["role"] == "user":
                batch_records.append(_batch_record_for_claude(tc_id, state["messages"], state["system"]))

        if not batch_records:
            continue

        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        job_name = f"bfcl-{role}-turn{turn_idx}-{timestamp}"
        input_key = f"bfcl/input/{job_name}.jsonl"
        output_prefix = f"bfcl/output/{job_name}/"

        print(f"\nTurn {turn_idx}: submitting {len(batch_records)} records as '{job_name}'...")
        input_uri = _upload_jsonl_to_s3(s3, batch_records, input_key)
        job_arn = _submit_batch_job(bedrock, job_name, model_id, input_uri, output_prefix)
        _wait_for_batch_job(bedrock, job_arn, job_name)

        responses = _download_batch_output(s3, output_prefix)
        print(f"  Downloaded {len(responses)} responses.")
        for tc_id, raw_text in responses.items():
            state = conversation_state[tc_id]
            state["turn_responses"].append(raw_text)
            state["messages"].append({"role": "assistant", "content": raw_text})

    written = 0
    for tc in test_cases:
        tc_id = tc.get("id", "unknown")
        state = conversation_state[tc_id]
        if not state["turn_responses"]:
            continue
        _write_trajectory(out_dir, tc_id, model_id, role, 0.0, tc, state["turn_responses"])
        written += 1

    print(f"\nDone. Wrote {written} trajectory files to {out_dir}/")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Collect BFCL trajectories")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--download-only", action="store_true", help="Download test cases and exit")
    group.add_argument("--role", choices=["strong", "weak"], help="Which model role to run")
    parser.add_argument("--provider", choices=["anthropic", "bedrock"], default="anthropic",
                        help="Inference provider (default: anthropic)")
    parser.add_argument("--batch", action="store_true", help="Use Bedrock Batch Inference (bedrock only)")
    parser.add_argument("--limit", type=int, default=None, help="Only process first N test cases")
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    if args.download_only:
        download_test_cases()
    elif args.provider == "anthropic":
        collect_anthropic(args.role, args.limit, args.temperature)
    elif args.batch:
        collect_batch(args.role, args.limit)
    else:
        collect_bedrock(args.role, args.limit, args.temperature)


if __name__ == "__main__":
    main()
