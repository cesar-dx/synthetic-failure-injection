"""
Canonical data schema for BFCL trajectory dataset.
Run as script to validate a dataset file:
    python src/schema.py --validate data/processed/dataset.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, field_validator


SYNTHETIC_ERROR_TYPES = {
    "wrong_parameter_value",
    "wrong_tool_selected",
    "missing_prerequisite_call",
    "redundant_call",
    "constraint_violation",
}


class InjectionMetadata(BaseModel):
    injection_model: str
    injection_strategy: Literal["zero_shot", "few_shot", "cot"]
    injected_turn_index: int
    injected_error_type: Literal[
        "wrong_parameter_value",
        "wrong_tool_selected",
        "missing_prerequisite_call",
        "redundant_call",
        "constraint_violation",
    ]
    injection_timestamp: str
    base_trajectory_path: str


class ToolCall(BaseModel):
    name: str
    arguments: dict[str, Any]


class Turn(BaseModel):
    turn_index: int
    user_message: str
    model_response_raw: str
    parsed_tool_calls: list[ToolCall]
    execution_result: dict[str, Any] | None
    ground_truth: list[dict[str, Any]]


class TrajectoryMetadata(BaseModel):
    bfcl_category: str
    collection_timestamp: str
    temperature: float
    bfcl_eval_output: dict[str, Any]

    @field_validator("collection_timestamp")
    @classmethod
    def parse_timestamp(cls, v: str) -> str:
        datetime.fromisoformat(v)  # raises if malformed
        return v


class Trajectory(BaseModel):
    id: str
    source: Literal["strong_model", "weak_model", "synthetic"]
    model: str
    label: Literal["success", "failure"]
    error_type: str | None
    turns: list[Turn]
    function_docs: list[dict[str, Any]]
    initial_config: dict[str, Any]
    metadata: TrajectoryMetadata
    injection_metadata: Optional[InjectionMetadata] = None

    @field_validator("error_type")
    @classmethod
    def error_type_consistent(cls, v: str | None, info: Any) -> str | None:
        label = info.data.get("label")
        source = info.data.get("source")
        if label == "success" and v is not None:
            raise ValueError("error_type must be null for successful trajectories")
        if label == "failure" and v is None:
            raise ValueError("error_type must be set for failed trajectories")
        if source == "synthetic" and v is not None and v not in SYNTHETIC_ERROR_TYPES:
            raise ValueError(
                f"Invalid synthetic error_type '{v}'. "
                f"Must be one of: {sorted(SYNTHETIC_ERROR_TYPES)}"
            )
        return v


def load_dataset(path: str) -> list[Trajectory]:
    records = []
    with open(path) as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(Trajectory.model_validate_json(line))
            except Exception as e:
                raise ValueError(f"Line {lineno}: {e}") from e
    return records


def validate_dataset(path: str) -> None:
    records = load_dataset(path)

    ids = [r.id for r in records]
    success_ids = {r.id for r in records if r.label == "success"}
    failure_ids = {r.id for r in records if r.label == "failure"}
    overlap = success_ids & failure_ids
    if overlap:
        print(f"ERROR: {len(overlap)} IDs appear as both success and failure: {list(overlap)[:5]}")
        sys.exit(1)

    if len(ids) != len(set(ids)):
        seen: set[str] = set()
        dupes = [i for i in ids if i in seen or seen.add(i)]  # type: ignore[func-returns-value]
        print(f"ERROR: duplicate IDs found: {dupes[:5]}")
        sys.exit(1)

    error_types_seen = {r.error_type for r in records if r.label == "failure"}
    bfcl_types = {
        "state_inconsistent",
        "response_inconsistent",
        "decoder_failed",
        "inference_error",
        "format_mismatch",
        "force_terminated",
    }
    organic_failures = [r for r in records if r.source != "synthetic" and r.label == "failure"]
    if organic_failures:
        organic_error_types = {r.error_type for r in organic_failures}
        missing = bfcl_types - organic_error_types
        if missing:
            print(f"WARNING: these BFCL error types are absent from organic failures: {missing}")

    synthetic = [r for r in records if r.source == "synthetic"]
    if synthetic:
        synthetic_error_types = {r.error_type for r in synthetic}
        missing_synthetic = SYNTHETIC_ERROR_TYPES - synthetic_error_types
        if missing_synthetic:
            print(f"WARNING: these synthetic error types are absent: {missing_synthetic}")

    successes = sum(1 for r in records if r.label == "success")
    organic_fail_count = sum(1 for r in records if r.source != "synthetic" and r.label == "failure")
    synthetic_count = sum(1 for r in records if r.source == "synthetic")
    print(
        f"OK — {len(records)} records: {successes} successes, "
        f"{organic_fail_count} organic failures, {synthetic_count} synthetic failures"
    )
    print(f"     Error types present: {sorted(t for t in error_types_seen if t)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate", metavar="PATH", help="Validate a dataset.jsonl file")
    args = parser.parse_args()
    if args.validate:
        validate_dataset(args.validate)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
