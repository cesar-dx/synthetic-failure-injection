"""
Evaluate collected trajectories and build the canonical dataset.

Evaluation is done locally: parsed tool calls are compared against the
BFCL ground truth. A turn is considered correct if the model produced a
call whose name matches at least one of the expected tool names. A
trajectory is labelled "success" if every turn with a ground-truth
expectation is correct.

Usage:
    python src/evaluate.py             # both models
    python src/evaluate.py --dry-run   # first 10 records
    python src/evaluate.py --role strong
    python src/evaluate.py --role weak
"""
from __future__ import annotations

import argparse
import json
import re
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
    """
    Best-effort extraction of JSON tool calls from model output.

    Uses raw_decode so nested argument objects (e.g. {"folder": "..."}) are
    handled correctly.  The old flat-regex approach silently dropped every call
    whose arguments contained nested braces.
    """
    calls = []
    decoder = json.JSONDecoder()
    i = 0
    while i < len(raw):
        if raw[i] == "{":
            try:
                obj, end = decoder.raw_decode(raw, i)
                if isinstance(obj, dict) and "name" in obj:
                    calls.append({"name": obj["name"], "arguments": obj.get("arguments", {})})
                i = end
            except json.JSONDecodeError:
                i += 1
        else:
            i += 1
    return calls


# ---------------------------------------------------------------------------
# Local trajectory evaluation
# ---------------------------------------------------------------------------

def _gt_names(gt_turn: list | dict | str) -> set[str]:
    """
    Extract expected tool names from one ground-truth turn entry.

    BFCL possible_answer ground truth uses call-string format, e.g.:
        "mv(source='final_report.pdf', destination='temp')"
    Legacy format uses {"name": "..."} dicts.
    Both formats (and lists of either) are handled here.
    """
    names: set[str] = set()
    if isinstance(gt_turn, str):
        # Parse function name from BFCL call-string: "funcname(...)"
        m = re.match(r'^(\w+)\(', gt_turn.strip())
        if m:
            names.add(m.group(1).lower())
    elif isinstance(gt_turn, dict):
        n = gt_turn.get("name", "")
        if n:
            names.add(n.lower())
    elif isinstance(gt_turn, list):
        for item in gt_turn:
            names |= _gt_names(item)
    return names


def _turn_correct(parsed_calls: list[dict], gt_turn: list | dict | None) -> bool:
    """
    A turn is correct if:
    - There is no ground-truth expectation, OR
    - ALL expected tool names appear in the parsed calls.

    Requiring all (not just one) matters when a turn needs multiple sequential
    calls (e.g. cd + mkdir + mv).  A model that calls only 'cd' and skips the
    rest should not be labelled a success.
    """
    if not gt_turn:
        return True
    expected = _gt_names(gt_turn)
    if not expected:
        return True  # GT exists but has no named calls → treat as pass
    if not parsed_calls:
        return False
    parsed_names = {c.get("name", "").lower() for c in parsed_calls}
    return expected.issubset(parsed_names)


def evaluate_trajectory_locally(raw_record: dict) -> dict:
    """
    Evaluate one raw trajectory dict (as written by collect.py).
    Returns a result dict with keys: valid (bool), error_type (str|None),
    execution_result_per_turn (list).
    """
    tc = raw_record.get("test_case", {})
    turn_responses = raw_record.get("turn_responses", [])
    question_turns = tc.get("question", [])
    ground_truth_turns = tc.get("ground_truth", [])

    per_turn: list[dict] = []
    resp_idx = 0
    first_error: str | None = None

    for t_idx, turn_group in enumerate(question_turns):
        user_msgs = [m for m in turn_group if m.get("role") == "user"]
        if not user_msgs:
            continue

        raw = turn_responses[resp_idx] if resp_idx < len(turn_responses) else ""
        resp_idx += 1

        parsed = parse_tool_calls(raw)
        gt = ground_truth_turns[t_idx] if t_idx < len(ground_truth_turns) else None

        correct = _turn_correct(parsed, gt)
        if not correct and first_error is None:
            # Classify the error type based on what went wrong
            expected_names = _gt_names(gt) if gt else set()
            parsed_names = {c.get("name", "").lower() for c in parsed}
            if not parsed:
                first_error = "missing_call"
            elif parsed_names and not (expected_names & parsed_names):
                first_error = "wrong_tool"
            else:
                first_error = "format_mismatch"

        per_turn.append({
            "turn_index": t_idx,
            "correct": correct,
            "parsed_calls": parsed,
            "expected_names": sorted(_gt_names(gt)) if gt else [],
        })

    all_correct = all(t["correct"] for t in per_turn)
    return {
        "valid": all_correct,
        "error_type": None if all_correct else first_error,
        "execution_result_per_turn": per_turn,
    }


def run_local_evaluate(traj_dir: Path) -> dict[str, dict]:
    """
    Evaluate every trajectory file in traj_dir.
    Returns {tc_id: eval_result_dict}.
    """
    results: dict[str, dict] = {}
    for path in sorted(traj_dir.glob("*.json")):
        with open(path) as f:
            raw = json.load(f)
        tc_id = raw.get("id", path.stem)
        results[tc_id] = evaluate_trajectory_locally(raw)
    return results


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

        if valid is None:
            continue

        question_turns = test_case.get("question", [])
        ground_truth_turns = test_case.get("ground_truth", [])
        per_turn_eval = eval_out.get("execution_result_per_turn", [])
        turns = []
        resp_index = 0
        for turn_index, turn_group in enumerate(question_turns):
            user_msgs = [m for m in turn_group if m["role"] == "user"]
            user_message = user_msgs[-1]["content"] if user_msgs else ""

            raw_resp = turn_responses[resp_index] if resp_index < len(turn_responses) else ""
            if user_msgs:
                resp_index += 1

            gt = ground_truth_turns[turn_index] if turn_index < len(ground_truth_turns) else []

            turn_eval = per_turn_eval[turn_index] if turn_index < len(per_turn_eval) else None

            turns.append({
                "turn_index": turn_index,
                "user_message": user_message,
                "model_response_raw": raw_resp,
                "parsed_tool_calls": parse_tool_calls(raw_resp),
                "execution_result": turn_eval,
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
        strong_eval = run_local_evaluate(TRAJ_STRONG)
        strong_records = build_records(TRAJ_STRONG, "strong_model", strong_eval, limit)
        successes = [r for r in strong_records if r["label"] == "success"]
        print(f"  {len(successes)} successes / {len(strong_records)} evaluated "
              f"(success rate: {len(successes)/max(len(strong_records),1)*100:.0f}%)")
        all_records.extend(successes)

    if args.role in ("weak", "both"):
        print("Evaluating weak model trajectories...")
        weak_eval = run_local_evaluate(TRAJ_WEAK)
        weak_records = build_records(TRAJ_WEAK, "weak_model", weak_eval, limit)
        failures = [r for r in weak_records if r["label"] == "failure"]
        print(f"  {len(failures)} organic failures / {len(weak_records)} evaluated "
              f"(failure rate: {len(failures)/max(len(weak_records),1)*100:.0f}%)")
        all_records.extend(failures)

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
    if args.dry_run:
        print("\nDry run complete. Run without --dry-run for full dataset.")


if __name__ == "__main__":
    main()
