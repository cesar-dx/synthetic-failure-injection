"""
Download BFCL-V3 multi-turn test cases and run inference via AWS Bedrock.

Usage:
    # Download test cases only
    python src/collect.py --download-only

    # On-demand inference (requires active quotas)
    python src/collect.py --role strong
    python src/collect.py --role weak
    python src/collect.py --role strong --limit 10   # dry run

    # Batch inference (separate quotas, works on new accounts)
    python src/collect.py --role strong --batch
    python src/collect.py --role strong --batch --limit 10   # dry run

Batch inference prerequisites:
    1. Set S3_BUCKET and BEDROCK_ROLE_ARN in .env
    2. The IAM role must have s3:GetObject/PutObject on your bucket
       and bedrock:InvokeModel / bedrock:CreateModelInvocationJob permissions
    3. Only Claude models are supported in batch mode (Llama uses a different format)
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
# Batch inference (turn-by-turn)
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


def _upload_jsonl_to_s3(s3: boto3.client, lines: list[dict], s3_key: str) -> str:
    body = "\n".join(json.dumps(l) for l in lines)
    s3.put_object(Bucket=S3_BUCKET, Key=s3_key, Body=body.encode())
    return f"s3://{S3_BUCKET}/{s3_key}"


def _submit_batch_job(
    bedrock: boto3.client, job_name: str, model_id: str, input_uri: str, output_prefix: str
) -> str:
    response = bedrock.create_model_invocation_job(
        jobName=job_name,
        modelId=model_id,
        inputDataConfig={"s3InputDataConfig": {"s3Uri": input_uri, "s3InputFormat": "JSONL"}},
        outputDataConfig={"s3OutputDataConfig": {"s3Uri": f"s3://{S3_BUCKET}/{output_prefix}"}},
        roleArn=BEDROCK_ROLE_ARN,
    )
    return response["jobArn"]


def _wait_for_batch_job(bedrock: boto3.client, job_arn: str, job_name: str) -> None:
    print(f"  Waiting for batch job {job_name}...", flush=True)
    while True:
        resp = bedrock.get_model_invocation_job(jobIdentifier=job_arn)
        status = resp["status"]
        if status == "Completed":
            print(f"  Job {job_name} completed.")
            return
        if status in ("Failed", "Stopped", "PartiallyCompleted"):
            msg = resp.get("message", "no message")
            raise RuntimeError(f"Batch job {job_name} ended with status {status}: {msg}")
        print(f"  Status: {status} — checking again in {BATCH_POLL_INTERVAL}s...")
        time.sleep(BATCH_POLL_INTERVAL)


def _download_batch_output(s3: boto3.client, output_prefix: str) -> dict[str, str]:
    """Returns {record_id: raw_response_text} for all completed records."""
    paginator = s3.get_paginator("list_objects_v2")
    results: dict[str, str] = {}
    for page in paginator.paginate(Bucket=S3_BUCKET, Prefix=output_prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if not key.endswith(".jsonl"):
                continue
            body = s3.get_object(Bucket=S3_BUCKET, Key=key)["Body"].read().decode()
            for line in body.splitlines():
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                record_id = record["recordId"]
                model_out = record.get("modelOutput", {})
                content = model_out.get("content", [])
                text = " ".join(b.get("text", "") for b in content if "text" in b)
                results[record_id] = text
    return results


def collect_batch(role: str, limit: int | None) -> None:
    if not S3_BUCKET:
        raise ValueError("S3_BUCKET is not set in .env — required for batch inference.")
    if not BEDROCK_ROLE_ARN:
        raise ValueError("BEDROCK_ROLE_ARN is not set in .env — required for batch inference.")

    model_id = STRONG_MODEL_ID if role == "strong" else WEAK_MODEL_ID
    out_dir = TRAJ_STRONG if role == "strong" else TRAJ_WEAK
    out_dir.mkdir(parents=True, exist_ok=True)

    test_cases = load_test_cases(limit)
    s3 = boto3.client("s3", region_name=AWS_REGION)
    bedrock = boto3.client("bedrock", region_name=AWS_REGION)

    # conversation_state[tc_id] = {"messages": [...], "turn_responses": [...], "system": "..."}
    conversation_state: dict[str, dict] = {}
    for tc in test_cases:
        tc_id = tc.get("id", "unknown")
        conversation_state[tc_id] = {
            "messages": [],
            "turn_responses": [],
            "system": build_system_prompt(tc),
            "test_case": tc,
        }

    max_turns = max(len(tc.get("question", [])) for tc in test_cases)
    print(f"Batch mode: {len(test_cases)} test cases, up to {max_turns} turns each.")
    print(f"Will submit {max_turns} batch job(s) sequentially.")

    for turn_idx in range(max_turns):
        # Build batch input for this turn — only cases that have a turn at this index
        batch_records = []
        for tc in test_cases:
            tc_id = tc.get("id", "unknown")
            question_turns = tc.get("question", [])
            if turn_idx >= len(question_turns):
                continue

            state = conversation_state[tc_id]
            turn_group = question_turns[turn_idx]

            # Add this turn's messages to the running history
            for msg in turn_group:
                state["messages"].append({"role": msg["role"], "content": msg["content"]})

            # Only submit if the last message is from the user
            if state["messages"] and state["messages"][-1]["role"] == "user":
                batch_records.append(
                    _batch_record_for_claude(tc_id, state["messages"], state["system"])
                )

        if not batch_records:
            continue

        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        job_name = f"bfcl-{role}-turn{turn_idx}-{timestamp}"
        input_key = f"bfcl/input/{job_name}.jsonl"
        output_prefix = f"bfcl/output/{job_name}/"

        print(f"\nTurn {turn_idx}: submitting {len(batch_records)} records as job '{job_name}'...")
        input_uri = _upload_jsonl_to_s3(s3, batch_records, input_key)
        job_arn = _submit_batch_job(bedrock, job_name, model_id, input_uri, output_prefix)
        _wait_for_batch_job(bedrock, job_arn, job_name)

        responses = _download_batch_output(s3, output_prefix)
        print(f"  Downloaded {len(responses)} responses.")

        # Incorporate responses back into conversation state
        for tc_id, raw_text in responses.items():
            state = conversation_state[tc_id]
            state["turn_responses"].append(raw_text)
            state["messages"].append({"role": "assistant", "content": raw_text})

    # Write final per-test-case output files
    written = 0
    for tc in test_cases:
        tc_id = tc.get("id", "unknown")
        state = conversation_state[tc_id]
        if not state["turn_responses"]:
            continue
        out_file = out_dir / f"{tc_id}.json"
        record = {
            "id": tc_id,
            "model": model_id,
            "role": role,
            "temperature": 0.0,
            "collection_timestamp": datetime.now(timezone.utc).isoformat(),
            "test_case": tc,
            "turn_responses": state["turn_responses"],
        }
        with open(out_file, "w") as f:
            json.dump(record, f)
        written += 1

    print(f"\nDone. Wrote {written} trajectory files to {out_dir}/")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Collect BFCL trajectories via AWS Bedrock")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--download-only", action="store_true", help="Download test cases and exit")
    group.add_argument("--role", choices=["strong", "weak"], help="Which model to run")
    parser.add_argument("--batch", action="store_true", help="Use Batch Inference instead of on-demand (Claude only)")
    parser.add_argument("--limit", type=int, default=None, help="Only process first N test cases")
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    if args.download_only:
        download_test_cases()
    elif args.batch:
        if args.role == "weak":
            print("Warning: Llama batch format differs from Claude — proceed with caution.")
        collect_batch(args.role, args.limit)
    else:
        collect(args.role, args.limit, args.temperature)


if __name__ == "__main__":
    main()
