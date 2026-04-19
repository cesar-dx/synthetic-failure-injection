"""
Run the BFCL evaluator on collected trajectories and convert results to
the canonical schema, writing dataset.jsonl and dataset_stats.json.

Usage:
    # Evaluate both models and build final dataset
    python src/evaluate.py

    # Dry run on first 10 records
    python src/evaluate.py --dry-run

    # Evaluate a single role
    python src/evaluate.py --role strong
    python src/evaluate.py --role weak
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).parent.parent
TRAJ_STRONG = ROOT / "data" / "trajectories" / "successful"
TRAJ_WEAK = ROOT / "data" / "trajectories" / "organic_failures"
PROCESSED = ROOT / "data" / "processed"

DATASET_OUT = PROCESSED / "dataset.jsonl"
STATS_OUT = PROCESSED / "dataset_stats.json"


# ---------------------------------------------------------------------------
# Parse raw model output into tool calls
# ---------------------------------------------------------------------------

def parse_tool_calls(raw: str) -> list[dict]:
    """Best-effort extraction of JSON tool calls from model output."""
    import re
    calls = []
    # Look for JSON objects that have a "name" key (tool call pattern)
    for match in re.finditer(r'\{[^{}]*"name"\s*:[^{}]*\}', raw, re.DOTALL):
        try:
            obj = json.loads(match.group())
            if "name" in obj:
                calls.append({"name": obj["name"], "arguments": obj.get("arguments", {})})
        except json.JSONDecodeError:
            pass
    return calls


# ---------------------------------------------------------------------------
# BFCL evaluator integration
# ---------------------------------------------------------------------------

def run_bfcl_evaluate(model_name: str, test_category: str) -> dict[str, dict]:
    """
    Invoke `bfcl evaluate` and parse per-ID results from the score directory.
    Returns {id: {"valid": bool, "error_type": str|None, ...}}.
    """
    cmd = [
        sys.executable, "-m", "bfcl", "evaluate",
        "--model", model_name,
        "--test-category", test_category,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    if result.returncode != 0:
        raise RuntimeError(
            f"bfcl evaluate failed:\nSTDOUT: {result.stdout}\nSTDERR: {result.stderr}"
        )

    # BFCL writes per-test-case scores under score/<model_name>/
    score_dir = ROOT / "score" / model_name
    eval_results: dict[str, dict] = {}
    for score_file in score_dir.glob("*.json"):
        with open(score_file) as f:
            data = json.load(f)
        # Handle both list and dict formats
        items = data if isinstance(data, list) else [data]
        for item in items:
            tc_id = item.get("id")
            if tc_id:
                eval_results[tc_id] = item
    return eval_results


# ---------------------------------------------------------------------------
# Build canonical records
# ---------------------------------------------------------------------------

def build_records(
    traj_dir: Path,
    source: str,
    eval_results: dict[str, dict],
    limit: int | None = None,
) -> list[dict]:
    files = sorted(traj_dir.glob("*.json"))
    if limit:
        files = files[:limit]

    records = []
    for path in files:
        with open(path) as f:
            raw_record = json.load(f)

        tc_id = raw_record["id"]
        test_case = raw_record["test_case"]
        turn_responses = raw_record["turn_responses"]
        eval_out = eval_results.get(tc_id, {"valid": None, "error_type": None})

        valid = eval_out.get("valid")
        error_type = eval_out.get("error_type") if not valid else None
        label = "success" if valid else "failure"

        # Skip if evaluation result is missing (not yet evaluated)
        if valid is None:
            continue

        # Build per-turn records
        question_turns = test_case.get("question", [])
        ground_truth_turns = test_case.get("ground_truth", [])
        turns = []
        resp_index = 0
        for turn_index, turn_group in enumerate(question_turns):
            user_msgs = [m for m in turn_group if m["role"] == "user"]
            user_message = user_msgs[-1]["content"] if user_msgs else ""

            raw_resp = turn_responses[resp_index] if resp_index < len(turn_responses) else ""
            if user_msgs:
                resp_index += 1

            gt = ground_truth_turns[turn_index] if turn_index < len(ground_truth_turns) else []

            turns.append({
                "turn_index": turn_index,
                "user_message": user_message,
                "model_response_raw": raw_resp,
                "parsed_tool_calls": parse_tool_calls(raw_resp),
                "execution_result": eval_out.get("execution_result_per_turn", [None] * 99)[turn_index]
                    if "execution_result_per_turn" in eval_out else None,
                "ground_truth": gt if isinstance(gt, list) else [gt],
            })

        record = {
            "id": tc_id,
            "source": source,
            "model": raw_record["model"],
            "label": label,
            "error_type": error_type,
            "turns": turns,
            "function_docs": test_case.get("function", []),
            "initial_config": test_case.get("initial_config", {}),
            "metadata": {
                "bfcl_category": "multi_turn_base",
                "collection_timestamp": raw_record["collection_timestamp"],
                "temperature": raw_record.get("temperature", 0.0),
                "bfcl_eval_output": eval_out,
            },
        }
        records.append(record)

    return records


# ---------------------------------------------------------------------------
# Dataset stats
# ---------------------------------------------------------------------------

def compute_stats(records: list[dict]) -> dict:
    failure_breakdown: dict[str, int] = defaultdict(int)
    successes = 0
    failures = 0
    for r in records:
        if r["label"] == "success":
            successes += 1
        else:
            failures += 1
            et = r["error_type"] or "unknown"
            failure_breakdown[et] += 1

    return {
        "total": len(records),
        "successes": successes,
        "organic_failures": failures,
        "failure_breakdown": dict(failure_breakdown),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BFCL trajectories and build dataset")
    parser.add_argument(
        "--role",
        choices=["strong", "weak", "both"],
        default="both",
        help="Which model's trajectories to evaluate (default: both)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Process only first 10 records")
    args = parser.parse_args()

    limit = 10 if args.dry_run else None
    PROCESSED.mkdir(parents=True, exist_ok=True)

    all_records: list[dict] = []

    if args.role in ("strong", "both"):
        print("Evaluating strong model trajectories...")
        strong_eval = run_bfcl_evaluate("claude-sonnet-4-5-bedrock", "multi_turn_base")
        strong_records = build_records(TRAJ_STRONG, "strong_model", strong_eval, limit)
        successes = [r for r in strong_records if r["label"] == "success"]
        print(f"  {len(successes)} successes from {len(strong_records)} evaluated")
        all_records.extend(successes)

    if args.role in ("weak", "both"):
        print("Evaluating weak model trajectories...")
        weak_eval = run_bfcl_evaluate("llama3-8b-bedrock", "multi_turn_base")
        weak_records = build_records(TRAJ_WEAK, "weak_model", weak_eval, limit)
        failures = [r for r in weak_records if r["label"] == "failure"]
        print(f"  {len(failures)} organic failures from {len(weak_records)} evaluated")
        all_records.extend(failures)

    # Sort by ID for deterministic output
    all_records.sort(key=lambda r: r["id"])

    print(f"Writing {len(all_records)} records to {DATASET_OUT}...")
    with open(DATASET_OUT, "w") as f:
        for record in all_records:
            f.write(json.dumps(record) + "\n")

    stats = compute_stats(all_records)
    with open(STATS_OUT, "w") as f:
        json.dump(stats, f, indent=2)

    print(f"Stats: {stats}")
    print(f"Dataset written to {DATASET_OUT}")
    print(f"Stats written to {STATS_OUT}")

    if args.dry_run:
        print("\nDry run complete. Run without --dry-run for full dataset.")


if __name__ == "__main__":
    main()
