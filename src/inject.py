"""
Stage 2: Error Injection — mutate successful trajectories into synthetic failures.

Three strategies × three models produce 9 injection configurations for comparison:

  Strategies: zero_shot, few_shot, cot
  Models:     gpt_5_4_pro, sonnet_4_6, opus_4_6

Output layout:
  data/trajectories/synthetic_failures/{model}__{strategy}/{tc_id}.json

Usage:
    python src/inject.py --strategy zero_shot --model gpt_5_4_pro --limit 200
    python src/inject.py --strategy all --model all        # all 9 combos
    python src/inject.py --strategy cot --model all --limit 50
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

# Add repo root to path so `from src.stackai import ...` works when run as script
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.stackai import StackAIClient  # noqa: E402

ROOT = Path(__file__).parent.parent
TRAJ_SUCCESSFUL = ROOT / "data" / "trajectories" / "successful"
TRAJ_ORGANIC    = ROOT / "data" / "trajectories" / "organic_failures"
TRAJ_SYNTHETIC  = ROOT / "data" / "trajectories" / "synthetic_failures"

ERROR_TYPES: list[str] = [
    "wrong_parameter_value",
    "wrong_tool_selected",
    "missing_prerequisite_call",
    "redundant_call",
    "constraint_violation",
]

INJECTION_MODELS:     list[str] = ["gpt_5_4", "sonnet_4_6", "opus_4_6"]
INJECTION_STRATEGIES: list[str] = ["zero_shot", "few_shot", "cot"]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_successful_trajectories(limit: int | None = None) -> list[dict]:
    files = sorted(TRAJ_SUCCESSFUL.glob("*.json"))
    if limit:
        files = files[:limit]
    records = []
    for p in files:
        with open(p) as f:
            records.append(json.load(f))
    print(f"Loaded {len(records)} successful trajectories from {TRAJ_SUCCESSFUL}")
    return records


def load_organic_failure_examples(n: int = 3) -> list[dict]:
    """Return up to n organic failure records for use as few-shot demonstrations."""
    files = sorted(TRAJ_ORGANIC.glob("*.json"))[:n]
    examples = []
    for p in files:
        with open(p) as f:
            examples.append(json.load(f))
    return examples


# ---------------------------------------------------------------------------
# Injection point selection
# ---------------------------------------------------------------------------

def select_injection_point(trajectory: dict, rng: random.Random) -> tuple[int, str]:
    """
    Pick a (turn_index, error_type) pair deterministically per trajectory.
    Avoids selecting turn 0 for missing_prerequisite_call (nothing to omit before it).
    """
    turn_responses = trajectory.get("turn_responses", [])
    n_turns = len(turn_responses)
    if n_turns == 0:
        return 0, rng.choice(ERROR_TYPES)

    error_type = rng.choice(ERROR_TYPES)

    if error_type == "missing_prerequisite_call" and n_turns > 1:
        # Must pick turn > 0 so there is a prior turn to omit
        turn_index = rng.randint(1, n_turns - 1)
    else:
        turn_index = rng.randint(0, n_turns - 1)

    return turn_index, error_type


# ---------------------------------------------------------------------------
# Prompt rendering helpers
# ---------------------------------------------------------------------------

def _format_trajectory(trajectory: dict) -> str:
    """Render a trajectory as readable numbered turns for injection prompts."""
    tc = trajectory.get("test_case", {})
    turn_responses = trajectory.get("turn_responses", [])
    question_turns = tc.get("question", [])

    lines: list[str] = []
    resp_idx = 0
    for t_idx, turn_group in enumerate(question_turns):
        user_msgs = [m for m in turn_group if m.get("role") == "user"]
        user_text = user_msgs[-1]["content"] if user_msgs else "(no user message)"
        lines.append(f"--- Turn {t_idx} ---")
        lines.append(f"User: {user_text}")

        raw = turn_responses[resp_idx] if resp_idx < len(turn_responses) else ""
        if user_msgs:
            resp_idx += 1
        lines.append(f"Model: {raw}")
        lines.append("")

    return "\n".join(lines)


def _shared_context(trajectory: dict, turn_index: int, error_type: str) -> str:
    tc = trajectory.get("test_case", {})
    function_docs = json.dumps(tc.get("function", []), indent=2)
    initial_config = json.dumps(tc.get("initial_config", {}), indent=2)
    traj_text = _format_trajectory(trajectory)

    error_defs = (
        "  * wrong_parameter_value: use the correct tool but pass a wrong argument "
        "(wrong type, out-of-range, or semantically incorrect value)\n"
        "  * wrong_tool_selected: call the wrong tool entirely for what the user is asking\n"
        "  * missing_prerequisite_call: omit a tool call that must precede the one you keep\n"
        "  * redundant_call: add an unnecessary duplicate or irrelevant tool call\n"
        "  * constraint_violation: make a call that violates an explicit constraint "
        "stated in the system prompt or user message"
    )

    return (
        "You are an expert at analyzing tool-using AI agent behavior.\n\n"
        "## Task\n"
        "You are given a successful multi-turn agent trajectory. "
        "Introduce a specific, realistic error into ONE turn so the result looks like "
        "something a real agent might naturally produce — not an obviously artificial corruption.\n\n"
        f"## Available Tools\n{function_docs}\n\n"
        f"## Initial State\n{initial_config}\n\n"
        f"## Full Trajectory\n{traj_text}\n"
        f"## Your Assignment\n"
        f"- Turn to corrupt (0-indexed): Turn {turn_index}\n"
        f"- Error type to inject: {error_type}\n"
        f"- Error type definitions:\n{error_defs}\n"
    )


def build_zero_shot_prompt(trajectory: dict, turn_index: int, error_type: str) -> str:
    return (
        _shared_context(trajectory, turn_index, error_type)
        + "\n## Instructions\n"
        "Rewrite ONLY the model response for Turn " + str(turn_index) + ". "
        "Keep all prose natural — the model should not announce its mistake; it just makes it. "
        "Return ONLY a JSON object with exactly these two keys:\n"
        '{"model_response_raw": "<rewritten response text>", '
        '"parsed_tool_calls": [{"name": "<tool>", "arguments": {<args>}}, ...]}\n'
        "Do not include any other text."
    )


def build_few_shot_prompt(
    trajectory: dict,
    turn_index: int,
    error_type: str,
    examples: list[dict],
) -> str:
    example_blocks: list[str] = []
    for i, ex in enumerate(examples, 1):
        ex_tc = ex.get("test_case", {})
        ex_responses = ex.get("turn_responses", [])
        ex_questions = ex_tc.get("question", [])
        # Find the last non-empty response
        last_resp = next((r for r in reversed(ex_responses) if r.strip()), "")
        # Find last user message
        last_user = ""
        for tg in reversed(ex_questions):
            user_msgs = [m for m in tg if m.get("role") == "user"]
            if user_msgs:
                last_user = user_msgs[-1]["content"]
                break
        example_blocks.append(
            f"### Example {i}\n"
            f"User request: {last_user[:300]}\n"
            f"Flawed model response: {last_resp[:500]}\n"
        )

    examples_text = "\n".join(example_blocks) if example_blocks else "(no examples available)"

    return (
        _shared_context(trajectory, turn_index, error_type)
        + "\n## Examples of Genuine Agent Failures\n"
        "Study the naturalness — the model does not announce its mistake; it just makes it.\n\n"
        + examples_text
        + "\n## Instructions\n"
        "Following the style of the examples above, rewrite ONLY the model response for Turn "
        + str(turn_index) + ". "
        "Return ONLY a JSON object with exactly these two keys:\n"
        '{"model_response_raw": "<rewritten response text>", '
        '"parsed_tool_calls": [{"name": "<tool>", "arguments": {<args>}}, ...]}\n'
        "Do not include any other text."
    )


def build_cot_prompt(trajectory: dict, turn_index: int, error_type: str) -> str:
    return (
        _shared_context(trajectory, turn_index, error_type)
        + "\n## Step 1 — Analyze Ripple Effects\n"
        "Before rewriting, reason through:\n"
        f"1. What does Turn {turn_index} currently do and what state does it leave?\n"
        f"2. If you inject '{error_type}' here, which downstream turns (if any) become inconsistent?\n"
        "3. Which specific aspect of the turn should be corrupted to minimize downstream "
        "inconsistency while still constituting a genuine error?\n\n"
        "Write your analysis inside <reasoning>...</reasoning> tags.\n\n"
        "## Step 2 — Rewrite\n"
        "After your <reasoning> block, return ONLY a JSON object with exactly these two keys:\n"
        '{"model_response_raw": "<rewritten response text>", '
        '"parsed_tool_calls": [{"name": "<tool>", "arguments": {<args>}}, ...]}\n'
        "No other text outside the tags and the JSON."
    )


def build_injection_prompt(
    strategy: str,
    trajectory: dict,
    turn_index: int,
    error_type: str,
    examples: list[dict],
) -> str:
    if strategy == "zero_shot":
        return build_zero_shot_prompt(trajectory, turn_index, error_type)
    if strategy == "few_shot":
        return build_few_shot_prompt(trajectory, turn_index, error_type, examples)
    if strategy == "cot":
        return build_cot_prompt(trajectory, turn_index, error_type)
    raise ValueError(f"Unknown strategy: {strategy}")


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------

def parse_injection_response(raw: str, strategy: str) -> dict | None:
    """
    Extract {model_response_raw, parsed_tool_calls} from model output.
    For CoT, strips <reasoning>...</reasoning> first.
    Returns None on failure (caller logs warning and skips).
    """
    text = raw

    # Strip CoT reasoning block
    if strategy == "cot":
        text = re.sub(r"<reasoning>.*?</reasoning>", "", text, flags=re.DOTALL).strip()

    # Attempt 1: direct parse
    try:
        obj = json.loads(text)
        if "model_response_raw" in obj:
            return obj
    except json.JSONDecodeError:
        pass

    # Attempt 2: scan for any JSON object containing model_response_raw
    # Uses raw_decode so nested structures (parsed_tool_calls array) are handled.
    decoder = json.JSONDecoder()
    candidates: list[dict] = []
    i = 0
    while i < len(text):
        if text[i] == "{":
            try:
                obj, end = decoder.raw_decode(text, i)
                if isinstance(obj, dict) and "model_response_raw" in obj:
                    candidates.append(obj)
                i = end
            except json.JSONDecodeError:
                i += 1
        else:
            i += 1
    if candidates:
        return candidates[-1]  # prefer last match (typically the final JSON block)

    # Attempt 3: find the outermost balanced brace block
    depth = 0
    start = None
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start is not None:
                candidate = text[start:i + 1]
                try:
                    obj = json.loads(candidate)
                    if "model_response_raw" in obj:
                        return obj
                except json.JSONDecodeError:
                    pass
                start = None

    return None


# ---------------------------------------------------------------------------
# Applying the injection
# ---------------------------------------------------------------------------

def apply_injection(trajectory: dict, turn_index: int, new_content: dict) -> list[dict]:
    """Return a copy of trajectory turns with the specified turn mutated."""
    tc = trajectory.get("test_case", {})
    turn_responses = trajectory.get("turn_responses", [])
    question_turns = tc.get("question", [])

    turns_out: list[dict] = []
    resp_idx = 0
    for t_idx, turn_group in enumerate(question_turns):
        user_msgs = [m for m in turn_group if m.get("role") == "user"]
        user_text = user_msgs[-1]["content"] if user_msgs else ""

        raw = turn_responses[resp_idx] if resp_idx < len(turn_responses) else ""
        if user_msgs:
            resp_idx += 1

        if t_idx == turn_index:
            raw = new_content.get("model_response_raw", raw)
            parsed = new_content.get("parsed_tool_calls", [])
        else:
            # Re-parse tool calls from the original response
            parsed = _quick_parse_tool_calls(raw)

        turns_out.append({
            "turn_index": t_idx,
            "user_message": user_text,
            "model_response_raw": raw,
            "parsed_tool_calls": parsed,
        })

    return turns_out


def _quick_parse_tool_calls(raw: str) -> list[dict]:
    """
    Best-effort tool call extraction — mirrors evaluate.py parse_tool_calls().
    Uses raw_decode so nested argument objects are handled correctly.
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
# Main injection pipeline
# ---------------------------------------------------------------------------

def inject_one(
    client: StackAIClient,
    trajectory: dict,
    model: str,
    strategy: str,
    examples: list[dict],
    out_dir: Path,
) -> bool:
    """
    Inject one trajectory. Returns True on success, False on skip/failure.
    """
    tc_id = trajectory.get("id", "unknown")
    out_file = out_dir / f"{tc_id}.json"
    if out_file.exists():
        return False  # resume: already done

    # Deterministic injection point per (tc_id, model, strategy)
    seed_str = f"{tc_id}_{model}_{strategy}"
    rng = random.Random(seed_str)
    turn_index, error_type = select_injection_point(trajectory, rng)

    # Build prompt
    prompt = build_injection_prompt(strategy, trajectory, turn_index, error_type, examples)

    # Call model
    try:
        raw_response = client.query(model, prompt)
    except Exception as exc:
        print(f"  [inject] SKIP {tc_id} ({model}/{strategy}): query failed — {exc}")
        return False

    # Parse response
    new_content = parse_injection_response(raw_response, strategy)
    if new_content is None:
        print(f"  [inject] SKIP {tc_id} ({model}/{strategy}): could not parse response")
        return False

    # Build mutated turns
    tc = trajectory.get("test_case", {})
    turn_responses = trajectory.get("turn_responses", [])

    # Preserve original turn for diffing
    q_turns = tc.get("question", [])
    resp_idx = 0
    original_raw = ""
    for t_idx, turn_group in enumerate(q_turns):
        user_msgs = [m for m in turn_group if m.get("role") == "user"]
        raw = turn_responses[resp_idx] if resp_idx < len(turn_responses) else ""
        if user_msgs:
            resp_idx += 1
        if t_idx == turn_index:
            original_raw = raw
            break

    mutated_turns = apply_injection(trajectory, turn_index, new_content)

    record = {
        "tc_id": tc_id,
        "injection_model": model,
        "injection_strategy": strategy,
        "injected_turn_index": turn_index,
        "injected_error_type": error_type,
        "injection_timestamp": datetime.now(timezone.utc).isoformat(),
        "base_trajectory_path": str(TRAJ_SUCCESSFUL / f"{tc_id}.json"),
        "turns": mutated_turns,
        "original_turn": {
            "model_response_raw": original_raw,
            "parsed_tool_calls": _quick_parse_tool_calls(original_raw),
        },
        "function_docs": tc.get("function", []),
        "initial_config": tc.get("initial_config", {}),
    }

    with open(out_file, "w") as f:
        json.dump(record, f)

    return True


def run_injection(model: str, strategy: str, limit: int | None) -> None:
    """Run injection for one (model, strategy) combo."""
    client = StackAIClient()
    trajectories = load_successful_trajectories(limit)

    if not trajectories:
        print("No successful trajectories found. Run collect.py --role strong first.")
        return

    # Load few-shot examples once (only needed for few_shot strategy)
    examples: list[dict] = []
    if strategy == "few_shot":
        examples = load_organic_failure_examples(n=3)
        if not examples:
            print("  WARNING: no organic failures found for few-shot examples; "
                  "falling back to zero-shot style")

    out_dir = TRAJ_SYNTHETIC / f"{model}__{strategy}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nInjecting: model={model}, strategy={strategy}, "
          f"n_trajectories={len(trajectories)}")

    success = skip = 0
    for traj in tqdm(trajectories, desc=f"{model}/{strategy}"):
        result = inject_one(client, traj, model, strategy, examples, out_dir)
        if result:
            success += 1
        else:
            skip += 1

    print(f"  Done: {success} injected, {skip} skipped/failed  → {out_dir}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inject synthetic failures into successful BFCL trajectories"
    )
    parser.add_argument(
        "--strategy",
        choices=INJECTION_STRATEGIES + ["all"],
        default="all",
        help="Injection strategy (default: all)",
    )
    parser.add_argument(
        "--model",
        choices=INJECTION_MODELS + ["all"],
        default="all",
        help="Injection model (default: all)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only process first N successful trajectories per combo",
    )
    args = parser.parse_args()

    models     = INJECTION_MODELS     if args.model    == "all" else [args.model]
    strategies = INJECTION_STRATEGIES if args.strategy == "all" else [args.strategy]

    for m in models:
        for s in strategies:
            run_injection(m, s, args.limit)

    print("\nAll injection runs complete.")
    print(f"Synthetic failures in: {TRAJ_SYNTHETIC}/")


if __name__ == "__main__":
    main()
