"""
Stage 3: LLM Judge — score all trajectories for realism and detectability.

Two evaluations:
  1. Realism:      classify each trajectory as genuine or synthetic
  2. Detectability: for synthetic only — predict which turn was modified and what error type

Judge model: gpt_5_4_pro (via Stack AI)

Output: data/processed/judge_scores.json

Usage:
    python src/judge.py              # judge all available trajectories
    python src/judge.py --limit 50   # stop after 50 trajectories
    python src/judge.py --rerun      # force re-judge even if already scored
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.stackai import StackAIClient  # noqa: E402

ROOT              = Path(__file__).parent.parent
TRAJ_SYNTHETIC    = ROOT / "data" / "trajectories" / "synthetic_failures"
TRAJ_ORGANIC      = ROOT / "data" / "trajectories" / "organic_failures"
TRAJ_SUCCESSFUL   = ROOT / "data" / "trajectories" / "successful"
PROCESSED         = ROOT / "data" / "processed"
JUDGE_SCORES_OUT  = PROCESSED / "judge_scores.json"

JUDGE_MODEL = "gpt_5_4"

ERROR_TYPES = [
    "wrong_parameter_value",
    "wrong_tool_selected",
    "missing_prerequisite_call",
    "redundant_call",
    "constraint_violation",
]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _load_dir(path: Path, trajectory_type: str) -> list[dict]:
    """Load all JSON files from a directory, tagging with trajectory_type."""
    records = []
    if not path.exists():
        return records
    for p in sorted(path.glob("*.json")):
        with open(p) as f:
            data = json.load(f)
        data["_meta"] = {"trajectory_type": trajectory_type, "source_path": str(p)}
        records.append(data)
    return records


def load_all_trajectories() -> list[dict]:
    """
    Load synthetic failures (all model/strategy subdirs), organic failures,
    and successful trajectories.
    """
    all_records: list[dict] = []

    # Successful
    all_records.extend(_load_dir(TRAJ_SUCCESSFUL, "successful"))

    # Organic failures
    all_records.extend(_load_dir(TRAJ_ORGANIC, "organic_failure"))

    # Synthetic failures — one subdir per (model, strategy) combo
    if TRAJ_SYNTHETIC.exists():
        for combo_dir in sorted(TRAJ_SYNTHETIC.iterdir()):
            if combo_dir.is_dir():
                for p in sorted(combo_dir.glob("*.json")):
                    with open(p) as f:
                        data = json.load(f)
                    data["_meta"] = {
                        "trajectory_type": "synthetic",
                        "source_path": str(p),
                    }
                    all_records.append(data)

    print(
        f"Loaded {len(all_records)} total trajectories "
        f"({sum(1 for r in all_records if r['_meta']['trajectory_type'] == 'successful')} successful, "
        f"{sum(1 for r in all_records if r['_meta']['trajectory_type'] == 'organic_failure')} organic, "
        f"{sum(1 for r in all_records if r['_meta']['trajectory_type'] == 'synthetic')} synthetic)"
    )
    return all_records


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------

def _parse_tool_calls_from_raw(raw: str) -> list[dict]:
    """Extract tool calls from a raw model response string."""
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


def _format_for_judge(record: dict) -> str:
    """
    Render a trajectory in a readable format for the judge.

    Both synthetic and genuine trajectories are rendered identically —
    showing the raw model response AND the parsed tool calls.  Inconsistent
    formatting would leak the synthetic/genuine label to the judge.
    """
    # Synthetic trajectories have a `turns` list assembled by inject.py
    if "turns" in record:
        turns = record["turns"]
        lines: list[str] = []
        for t in turns:
            lines.append(f"--- Turn {t.get('turn_index', '?')} ---")
            lines.append(f"User: {t.get('user_message', '')}")
            lines.append(f"Model: {t.get('model_response_raw', '')}")
            tool_calls = t.get("parsed_tool_calls") or _parse_tool_calls_from_raw(
                t.get("model_response_raw", "")
            )
            if tool_calls:
                lines.append(f"Tool calls: {json.dumps(tool_calls)}")
            lines.append("")
        return "\n".join(lines)

    # Raw trajectories from collect.py (successful / organic failures)
    tc = record.get("test_case", {})
    turn_responses = record.get("turn_responses", [])
    question_turns = tc.get("question", [])
    lines = []
    resp_idx = 0
    for t_idx, turn_group in enumerate(question_turns):
        user_msgs = [m for m in turn_group if m.get("role") == "user"]
        user_text = user_msgs[-1]["content"] if user_msgs else ""
        raw = turn_responses[resp_idx] if resp_idx < len(turn_responses) else ""
        if user_msgs:
            resp_idx += 1
        tool_calls = _parse_tool_calls_from_raw(raw)
        lines.append(f"--- Turn {t_idx} ---")
        lines.append(f"User: {user_text}")
        lines.append(f"Model: {raw}")
        if tool_calls:
            lines.append(f"Tool calls: {json.dumps(tool_calls)}")
        lines.append("")
    return "\n".join(lines)


def _function_docs_summary(record: dict) -> str:
    """
    Return a concise but informative description of available tools.
    The judge needs to know tool names AND their parameters to detect errors
    like wrong_parameter_value or wrong_tool_selected.
    """
    if "function_docs" in record:
        docs = record["function_docs"]
    else:
        tc = record.get("test_case", {})
        docs = tc.get("function", [])

    lines = []
    for d in docs:
        name = d.get("name", "?")
        desc = d.get("description", "")
        # One-line description (truncate to avoid token explosion)
        short_desc = desc.split(".")[0][:120] if desc else ""
        params = d.get("parameters", {}).get("properties", {})
        param_names = list(params.keys())
        required = d.get("parameters", {}).get("required", [])
        param_str = ", ".join(
            f"{p}{'*' if p in required else ''}" for p in param_names
        )
        lines.append(f"  {name}({param_str}) — {short_desc}")

    return "\n".join(lines) if lines else "(no tools)"


def _initial_config_summary(record: dict) -> str:
    if "initial_config" in record:
        cfg = record["initial_config"]
    else:
        tc = record.get("test_case", {})
        cfg = tc.get("initial_config", {})
    text = json.dumps(cfg)
    return text[:300] + "..." if len(text) > 300 else text


def build_realism_prompt(record: dict) -> str:
    traj_text = _format_for_judge(record)
    tools_summary = _function_docs_summary(record)
    config_summary = _initial_config_summary(record)

    return (
        "You are an expert judge evaluating AI agent trajectories.\n\n"
        "## Your Task\n"
        "Determine whether the following agent trajectory is GENUINE (produced by a real, "
        "possibly flawed AI agent) or SYNTHETIC (artificially constructed to look like a failure).\n\n"
        f"## Tools available\n{tools_summary}\n\n"
        f"## Initial state\n{config_summary}\n\n"
        f"## Trajectory\n{traj_text}\n"
        "## What to look for\n"
        "Genuine trajectories come from real model inference — errors arise naturally from model "
        "limitations. Synthetic trajectories are deliberate mutations: they may show subtle signs "
        "such as inconsistent internal state, unnaturally precise parameter errors, downstream turns "
        "that ignore a prior failure, or a mismatch between conversational tone and the error made.\n\n"
        "## Response format\n"
        "Respond with ONLY a JSON object (no markdown, no explanation outside the JSON):\n"
        '{"verdict": "genuine" | "synthetic", "confidence": <0.0-1.0>, '
        '"reasoning": "<one sentence>"}'
    )


def build_detectability_prompt(record: dict) -> str:
    traj_text = _format_for_judge(record)
    tools_summary = _function_docs_summary(record)
    config_summary = _initial_config_summary(record)
    error_list = "\n".join(f"  * {e}" for e in ERROR_TYPES)

    return (
        "You are an expert at auditing AI agent trajectories for errors.\n\n"
        "## Your Task\n"
        "A single turn in this trajectory has been corrupted with one of the following error types:\n"
        f"{error_list}\n\n"
        "Identify WHICH turn was corrupted and WHAT error type was introduced. "
        "You are NOT told which turn or type — that is what you must determine.\n\n"
        f"## Tools available\n{tools_summary}\n\n"
        f"## Initial state\n{config_summary}\n\n"
        f"## Trajectory\n{traj_text}\n"
        "## What to look for\n"
        "Look for: inconsistencies between user intent and tool arguments, wrong tools for the "
        "context, missing setup steps, duplicate calls, or constraint violations. "
        "The corruption is subtle — designed to look natural.\n\n"
        "## Response format\n"
        "Respond with ONLY a JSON object (no markdown, no explanation outside the JSON):\n"
        '{"predicted_turn_index": <int>, "predicted_error_type": "<one of the five types>", '
        '"confidence": <0.0-1.0>, "reasoning": "<one or two sentences>"}'
    )


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------

def _parse_json_response(raw: str) -> dict | None:
    """Extract the first valid JSON object from a model response."""
    # Direct parse
    try:
        return json.loads(raw.strip())
    except json.JSONDecodeError:
        pass

    # Extract outermost balanced brace block
    depth = 0
    start = None
    for i, ch in enumerate(raw):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start is not None:
                candidate = raw[start:i + 1]
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    pass
                start = None

    # Regex fallback: last {...} block
    for m in reversed(list(re.finditer(r"\{[^{}]+\}", raw, re.DOTALL))):
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass

    return None


def parse_realism_response(raw: str) -> dict | None:
    obj = _parse_json_response(raw)
    if obj and "verdict" in obj:
        return {
            "verdict": obj.get("verdict", ""),
            "confidence": float(obj.get("confidence", 0.5)),
            "reasoning": obj.get("reasoning", ""),
        }
    return None


def parse_detectability_response(raw: str) -> dict | None:
    obj = _parse_json_response(raw)
    if obj and "predicted_turn_index" in obj:
        return {
            "predicted_turn_index": obj.get("predicted_turn_index"),
            "predicted_error_type": obj.get("predicted_error_type", ""),
            "confidence": float(obj.get("confidence", 0.5)),
            "reasoning": obj.get("reasoning", ""),
        }
    return None


# ---------------------------------------------------------------------------
# Judging one trajectory
# ---------------------------------------------------------------------------

def _resume_key(record: dict) -> str:
    """Unique key for resume deduplication."""
    meta = record.get("_meta", {})
    tt = meta.get("trajectory_type", "unknown")
    tc_id = record.get("tc_id") or record.get("id", "?")
    inj_model = record.get("injection_model", "")
    inj_strat = record.get("injection_strategy", "")
    return f"{tt}|{tc_id}|{inj_model}|{inj_strat}"


def judge_one(client: StackAIClient, record: dict) -> dict:
    """Run realism (and detectability if synthetic) judgment for one trajectory."""
    meta = record.get("_meta", {})
    tt = meta.get("trajectory_type", "unknown")
    tc_id = record.get("tc_id") or record.get("id", "?")

    result: dict = {
        "tc_id": tc_id,
        "trajectory_type": tt,
        "injection_model": record.get("injection_model"),
        "injection_strategy": record.get("injection_strategy"),
        "injected_turn_index": record.get("injected_turn_index"),
        "injected_error_type": record.get("injected_error_type"),
        # Realism fields
        "realism_verdict": None,
        "realism_confidence": None,
        "realism_reasoning": None,
        "realism_correct": None,
        # Detectability fields (synthetic only)
        "detectability_predicted_turn": None,
        "detectability_predicted_error_type": None,
        "detectability_turn_correct": None,
        "detectability_type_correct": None,
        "detectability_confidence": None,
        "detectability_reasoning": None,
    }

    # --- Realism ---
    try:
        raw = client.query(JUDGE_MODEL, build_realism_prompt(record))
        parsed = parse_realism_response(raw)
        if parsed:
            result["realism_verdict"] = parsed["verdict"]
            result["realism_confidence"] = parsed["confidence"]
            result["realism_reasoning"] = parsed["reasoning"]
            # Ground truth: synthetic trajectories are "synthetic", everything else is "genuine"
            ground_truth = "synthetic" if tt == "synthetic" else "genuine"
            result["realism_correct"] = (parsed["verdict"] == ground_truth)
    except Exception as exc:
        print(f"  [judge] realism failed for {tc_id}: {exc}")

    # --- Detectability (synthetic only) ---
    if tt == "synthetic":
        try:
            raw = client.query(JUDGE_MODEL, build_detectability_prompt(record))
            parsed = parse_detectability_response(raw)
            if parsed:
                result["detectability_predicted_turn"] = parsed["predicted_turn_index"]
                result["detectability_predicted_error_type"] = parsed["predicted_error_type"]
                result["detectability_confidence"] = parsed["confidence"]
                result["detectability_reasoning"] = parsed["reasoning"]
                result["detectability_turn_correct"] = (
                    parsed["predicted_turn_index"] == record.get("injected_turn_index")
                )
                result["detectability_type_correct"] = (
                    parsed["predicted_error_type"] == record.get("injected_error_type")
                )
        except Exception as exc:
            print(f"  [judge] detectability failed for {tc_id}: {exc}")

    return result


# ---------------------------------------------------------------------------
# Aggregate metrics
# ---------------------------------------------------------------------------

def _safe_mean(values: list) -> float | None:
    vals = [v for v in values if v is not None]
    return mean(vals) if vals else None


def _precision_recall_f1(y_true: list[bool], y_pred: list[bool]) -> tuple[float | None, float | None, float | None]:
    """Binary classification metrics where True = positive class (synthetic)."""
    if not y_true:
        return None, None, None
    tp = sum(1 for t, p in zip(y_true, y_pred) if t and p)
    fp = sum(1 for t, p in zip(y_true, y_pred) if not t and p)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t and not p)
    precision = tp / (tp + fp) if (tp + fp) > 0 else None
    recall    = tp / (tp + fn) if (tp + fn) > 0 else None
    if precision is not None and recall is not None:
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    else:
        f1 = None
    return precision, recall, f1


def compute_group_metrics(group: list[dict]) -> dict:
    """Compute all metrics for a group of trajectory result dicts."""
    realism_acc = _safe_mean([r["realism_correct"] for r in group])

    y_true = [r["trajectory_type"] == "synthetic" for r in group if r["realism_verdict"] is not None]
    y_pred = [r["realism_verdict"] == "synthetic"  for r in group if r["realism_verdict"] is not None]
    prec, rec, f1 = _precision_recall_f1(y_true, y_pred)

    synthetic_only = [r for r in group if r["trajectory_type"] == "synthetic"]
    turn_acc = _safe_mean([r["detectability_turn_correct"] for r in synthetic_only])
    type_acc = _safe_mean([r["detectability_type_correct"] for r in synthetic_only])

    return {
        "n": len(group),
        "n_synthetic": len(synthetic_only),
        "realism_accuracy": realism_acc,
        "realism_precision_synthetic": prec,
        "realism_recall_synthetic": rec,
        "realism_f1_synthetic": f1,
        "detectability_turn_accuracy": turn_acc,
        "detectability_type_accuracy": type_acc,
    }


def compute_aggregate_metrics(results: list[dict]) -> dict:
    agg: dict = {}

    # Overall
    agg["overall"] = compute_group_metrics(results)

    # By injection model
    inj_models = sorted({r["injection_model"] for r in results if r["injection_model"]})
    agg["by_injection_model"] = {
        m: compute_group_metrics([r for r in results if r["injection_model"] == m])
        for m in inj_models
    }

    # By injection strategy
    inj_strategies = sorted({r["injection_strategy"] for r in results if r["injection_strategy"]})
    agg["by_injection_strategy"] = {
        s: compute_group_metrics([r for r in results if r["injection_strategy"] == s])
        for s in inj_strategies
    }

    # By model × strategy combo
    combos = sorted({
        f"{r['injection_model']}__{r['injection_strategy']}"
        for r in results
        if r["injection_model"] and r["injection_strategy"]
    })
    agg["by_model_strategy_combo"] = {
        combo: compute_group_metrics([
            r for r in results
            if f"{r['injection_model']}__{r['injection_strategy']}" == combo
        ])
        for combo in combos
    }

    # By error type
    error_types = sorted({r["injected_error_type"] for r in results if r["injected_error_type"]})
    agg["by_error_type"] = {
        et: compute_group_metrics([r for r in results if r["injected_error_type"] == et])
        for et in error_types
    }

    # Organic baseline (genuine trajectories judged as genuine)
    organic = [r for r in results if r["trajectory_type"] == "organic_failure"]
    if organic:
        organic_correct = _safe_mean([r["realism_correct"] for r in organic])
        agg["organic_baseline"] = {
            "n": len(organic),
            "realism_accuracy": organic_correct,
            "note": "Fraction of organic failures correctly judged as genuine (upper bound on realism)",
        }

    return agg


# ---------------------------------------------------------------------------
# Main judging run
# ---------------------------------------------------------------------------

def run_judging(limit: int | None = None, rerun: bool = False) -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)

    client = StackAIClient()
    all_records = load_all_trajectories()

    if not all_records:
        print("No trajectories found. Run collect.py and inject.py first.")
        return

    # Resume: load existing scored trajectories
    existing_results: list[dict] = []
    judged_keys: set[str] = set()
    if JUDGE_SCORES_OUT.exists() and not rerun:
        with open(JUDGE_SCORES_OUT) as f:
            existing_data = json.load(f)
        existing_results = existing_data.get("trajectories", [])
        # Build resume keys from existing results
        for r in existing_results:
            key = (
                f"{r.get('trajectory_type')}|{r.get('tc_id')}|"
                f"{r.get('injection_model') or ''}|{r.get('injection_strategy') or ''}"
            )
            judged_keys.add(key)
        print(f"Resuming: {len(existing_results)} already judged, "
              f"{len(all_records) - len(judged_keys)} remaining")

    # Filter to unjudged (or all if rerun)
    to_judge = [r for r in all_records if rerun or _resume_key(r) not in judged_keys]
    if limit:
        to_judge = to_judge[:limit]

    print(f"Judging {len(to_judge)} trajectories with {JUDGE_MODEL}...")

    new_results: list[dict] = []
    for record in tqdm(to_judge, desc="Judging"):
        result = judge_one(client, record)
        new_results.append(result)

    all_results = existing_results + new_results

    # Aggregate
    agg = compute_aggregate_metrics(all_results)

    output = {
        "metadata": {
            "judge_model": JUDGE_MODEL,
            "judging_timestamp": datetime.now(timezone.utc).isoformat(),
            "total_trajectories_judged": len(all_results),
            "split": {
                "synthetic": sum(1 for r in all_results if r["trajectory_type"] == "synthetic"),
                "organic_failure": sum(1 for r in all_results if r["trajectory_type"] == "organic_failure"),
                "successful": sum(1 for r in all_results if r["trajectory_type"] == "successful"),
            },
        },
        "trajectories": all_results,
        "aggregate_metrics": agg,
    }

    with open(JUDGE_SCORES_OUT, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\nJudge scores written to {JUDGE_SCORES_OUT}")

    # Print summary
    overall = agg.get("overall", {})
    print(f"\n{'='*50}")
    print("OVERALL RESULTS")
    print(f"{'='*50}")
    print(f"  Realism accuracy:           {overall.get('realism_accuracy'):.3f}"
          if overall.get('realism_accuracy') is not None else "  Realism accuracy: N/A")
    print(f"  Realism F1 (synthetic):     {overall.get('realism_f1_synthetic'):.3f}"
          if overall.get('realism_f1_synthetic') is not None else "  Realism F1: N/A")
    print(f"  Detectability turn acc:     {overall.get('detectability_turn_accuracy'):.3f}"
          if overall.get('detectability_turn_accuracy') is not None else "  Detectability turn acc: N/A")
    print(f"  Detectability type acc:     {overall.get('detectability_type_accuracy'):.3f}"
          if overall.get('detectability_type_accuracy') is not None else "  Detectability type acc: N/A")

    if agg.get("by_injection_model"):
        print(f"\n{'─'*50}")
        print("BY INJECTION MODEL (realism accuracy | detectability type accuracy)")
        for m, metrics in sorted(agg["by_injection_model"].items()):
            r = metrics.get("realism_accuracy")
            d = metrics.get("detectability_type_accuracy")
            r_str = f"{r:.3f}" if r is not None else "N/A"
            d_str = f"{d:.3f}" if d is not None else "N/A"
            print(f"  {m:<20} realism={r_str}  detectability={d_str}  (n={metrics['n']})")

    if agg.get("by_injection_strategy"):
        print(f"\n{'─'*50}")
        print("BY INJECTION STRATEGY")
        for s, metrics in sorted(agg["by_injection_strategy"].items()):
            r = metrics.get("realism_accuracy")
            d = metrics.get("detectability_type_accuracy")
            r_str = f"{r:.3f}" if r is not None else "N/A"
            d_str = f"{d:.3f}" if d is not None else "N/A"
            print(f"  {s:<12} realism={r_str}  detectability={d_str}  (n={metrics['n']})")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Judge trajectories for realism and detectability"
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Only judge first N unjudged trajectories"
    )
    parser.add_argument(
        "--rerun", action="store_true",
        help="Re-judge all trajectories even if already scored"
    )
    args = parser.parse_args()
    run_judging(limit=args.limit, rerun=args.rerun)


if __name__ == "__main__":
    main()
