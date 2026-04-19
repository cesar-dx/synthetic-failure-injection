# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Research project: **Synthetic Failure Injection for Tool Use Agent Evaluation**

Goal: Evaluate whether LLMs can automatically generate realistic, structured failure trajectories for tool-using agents, and identify where this breaks down. No model training — inference-only.

## Proposed Pipeline

Three-stage architecture:

1. **Data Collection** — 800 multi-turn test cases from BFCL-V3 (Berkeley Function Calling Leaderboard). Run a weaker model on the same tasks to build an organic failure corpus as a realism baseline.

2. **Error Injection** — Apply three strategies to mutate successful trajectories into failures:
   - Zero-shot prompting
   - Few-shot in-context learning
   - Chain-of-thought counterfactual synthesis (reasons through downstream steps before rewriting)

   Five error types in the taxonomy: wrong parameter value, wrong tool selected, missing prerequisite call, redundant call, constraint violation.

3. **Evaluation** — Two metrics:
   - *Realism*: Can a judge LLM (GPT-4o) distinguish synthetic from genuine failures?
   - *Detectability*: Can a judge identify which step was modified and classify the error type?

   Calibration: hand-annotate ~100 trajectories for inter-annotator agreement.

## Key Technical Challenge

The **ripple effect** — modifying an intermediate step can cause downstream inconsistencies that make synthetic failures easy to detect. The CoT injection strategy is designed to measure and mitigate this.

## Technology Stack

- **Models**: GPT-4o and Claude Sonnet (generation + judging roles)
- **Dataset**: BFCL-V3 + BFCL evaluator
- **Language**: Python

## Development Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in AWS credentials and model IDs
aws configure          # set up AWS CLI with YC-event credits
```

AWS Bedrock is used for all inference (pays with AWS credits). Enable model access in the Bedrock console for `us-east-1`: Claude Sonnet and Llama-3-8B.

## Running the Pipeline

```bash
# Full end-to-end run
./scripts/build_dataset.sh

# Dry run (first 10 test cases — use this to verify setup)
./scripts/build_dataset.sh --dry-run
```

Individual steps:
```bash
python src/collect.py --download-only          # download BFCL-V3 test cases
python src/collect.py --role strong [--limit N] # run Claude Sonnet via Bedrock
python src/collect.py --role weak   [--limit N] # run Llama-3-8B via Bedrock
python src/evaluate.py                          # evaluate + build dataset.jsonl
python src/schema.py --validate data/processed/dataset.jsonl  # validate output
```

## Output Format

`data/processed/dataset.jsonl` — one JSON record per line. Each record:
- `id`, `source` (`strong_model`/`weak_model`), `model`, `label` (`success`/`failure`), `error_type`
- `turns[]` — per-turn: `user_message`, `model_response_raw`, `parsed_tool_calls`, `execution_result`, `ground_truth`
- `function_docs`, `initial_config`, `metadata`

`data/processed/dataset_stats.json` — aggregate counts by label and error type.

Schema is enforced by Pydantic models in `src/schema.py`.
