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
from typing import Any, Literal

from pydantic import BaseModel, field_validator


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
    source: Literal["strong_model", "weak_model"]
    model: str
    label: Literal["success", "failure"]
    error_type: str | None
    turns: list[Turn]
    function_docs: list[dict[str, Any]]
    initial_config: dict[str, Any]
    metadata: TrajectoryMetadata

    @field_validator("error_type")
    @classmethod
    def error_type_consistent(cls, v: str | None, info: Any) -> str | None:
        label = info.data.get("label")
        if label == "success" and v is not None:
            raise ValueError("error_type must be null for successful trajectories")
        if label == "failure" and v is None:
            raise ValueError("error_type must be set for failed trajectories")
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
    expected_types = {
        "state_inconsistent",
        "response_inconsistent",
        "decoder_failed",
        "inference_error",
        "format_mismatch",
        "force_terminated",
    }
    missing = expected_types - error_types_seen
    if missing:
        print(f"WARNING: these error types are absent from failures: {missing}")

    successes = sum(1 for r in records if r.label == "success")
    failures = sum(1 for r in records if r.label == "failure")
    print(f"OK — {len(records)} records: {successes} successes, {failures} failures")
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
