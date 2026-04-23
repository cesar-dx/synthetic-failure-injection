# Synthetic Failure Injection for Tool Use Agent Evaluation

Research project exploring whether LLMs can automatically generate realistic, structured failure trajectories for tool-using agents — and where this breaks down.

No model training. Inference-only.

---

## Overview

Evaluating tool-using agents requires diverse failure examples, but real failures are expensive to collect. This project generates synthetic failures by mutating successful agent trajectories and then measures how realistic and detectable those synthetic failures are.

**Three-stage pipeline:**

```
BFCL-V3 test cases
       |
       v
[Stage 1: Data Collection]
  - Strong model (Claude Sonnet)  →  successful trajectories
  - Weak model (Claude Haiku)     →  organic failures (realism baseline)
       |
       v
[Stage 2: Error Injection]
  - Zero-shot prompting
  - Few-shot in-context learning
  - Chain-of-thought counterfactual synthesis
       |
       v
[Stage 3: Evaluation]
  - Realism:      Can a judge LLM tell synthetic from genuine failures?
  - Detectability: Can a judge find the modified step and name the error type?
```

### Error Taxonomy

| Error Type | Description |
|---|---|
| `wrong_parameter_value` | Correct tool, wrong argument |
| `wrong_tool_selected` | Wrong tool for the task |
| `missing_prerequisite_call` | Required prior step omitted |
| `redundant_call` | Unnecessary duplicate or irrelevant call |
| `constraint_violation` | Call violates a stated constraint |

### Key Technical Challenge

The **ripple effect** — modifying an intermediate step can cause downstream inconsistencies that make synthetic failures trivially detectable. The chain-of-thought injection strategy reasons through downstream consequences before rewriting, and is the main mitigation being studied.

---

## Repository Structure

```
synthetic_failure_injection/
├── src/
│   ├── collect.py       # Download BFCL-V3 and run model inference
│   ├── evaluate.py      # Run BFCL evaluator, build canonical dataset
│   └── schema.py        # Pydantic models + dataset validator
├── scripts/
│   └── build_dataset.sh # End-to-end pipeline script
├── data/                # Created at runtime
│   ├── raw/             # Downloaded BFCL-V3 test cases
│   ├── trajectories/
│   │   ├── successful/       # Strong model trajectories
│   │   └── organic_failures/ # Weak model trajectories
│   └── processed/
│       ├── dataset.jsonl      # Canonical output dataset
│       └── dataset_stats.json # Aggregate counts
└── research_papers/     # Related work (PDFs)
```

---

## Setup

**Prerequisites:** Python 3.10+, pip

```bash
git clone https://github.com/aliciachen45/synthetic_failure_injection.git
cd synthetic_failure_injection
pip install -r requirements.txt
cp .env.example .env   # fill in credentials
```

### Credentials

Create a `.env` file with the following (use whichever provider you have access to):

```bash
# Anthropic API (recommended)
ANTHROPIC_API_KEY=sk-ant-...

# AWS Bedrock (alternative)
AWS_DEFAULT_REGION=us-east-1
S3_BUCKET=your-bucket-name          # only needed for batch mode
BEDROCK_ROLE_ARN=arn:aws:iam::...   # only needed for batch mode
```

For AWS Bedrock, also run `aws configure` and enable model access in the Bedrock console (`us-east-1`) for Claude Sonnet and Llama-3-8B.

---

## Running the Pipeline

### Full run

```bash
./scripts/build_dataset.sh
```

### Dry run (first 10 test cases — use this to verify setup)

```bash
./scripts/build_dataset.sh --dry-run
```

### Individual steps

```bash
# 1. Download BFCL-V3 test cases (~800 multi-turn cases)
python src/collect.py --download-only

# 2. Run strong model (successful trajectories)
python src/collect.py --role strong --provider anthropic
python src/collect.py --role strong --provider anthropic --limit 10  # dry run

# 3. Run weak model (organic failures)
python src/collect.py --role weak --provider anthropic

# 4. Evaluate trajectories + build canonical dataset
python src/evaluate.py

# 5. Validate output schema
python src/schema.py --validate data/processed/dataset.jsonl
```

#### Bedrock alternatives

```bash
# On-demand inference
python src/collect.py --role strong                    # uses Bedrock by default
python src/collect.py --role strong --limit 10         # dry run

# Batch inference (requires S3_BUCKET + BEDROCK_ROLE_ARN)
python src/collect.py --role strong --batch
python src/collect.py --role strong --batch --limit 10
```

---

## Output Format

### `data/processed/dataset.jsonl`

One JSON record per line. Schema enforced by Pydantic models in `src/schema.py`.

```jsonc
{
  "id": "multi_turn_base_0",
  "source": "strong_model",          // or "weak_model"
  "model": "claude-sonnet-4-5-...",
  "label": "success",                // or "failure"
  "error_type": null,                // null for success; error type string for failure
  "turns": [
    {
      "turn_index": 0,
      "user_message": "...",
      "model_response_raw": "...",
      "parsed_tool_calls": [{"name": "...", "arguments": {...}}],
      "execution_result": {...},
      "ground_truth": [...]
    }
  ],
  "function_docs": [...],
  "initial_config": {...},
  "metadata": {
    "bfcl_category": "multi_turn_base",
    "collection_timestamp": "2025-...",
    "temperature": 0.0,
    "bfcl_eval_output": {...}
  }
}
```

### `data/processed/dataset_stats.json`

```jsonc
{
  "total": 800,
  "successes": 600,
  "organic_failures": 200,
  "failure_breakdown": {"state_inconsistent": 80, ...}
}
```

---

## Models

| Role | Anthropic API | AWS Bedrock |
|---|---|---|
| Strong (success generator) | `claude-sonnet-4-5-20250929` | `us.anthropic.claude-sonnet-4-5-20250929-v1:0` |
| Weak (failure generator) | `claude-haiku-4-5-20251001` | `us.anthropic.claude-haiku-4-5-20251001-v1:0` |
| Judge | GPT-4o / Claude Sonnet | — |

Override model IDs via environment variables: `STRONG_MODEL_ID`, `WEAK_MODEL_ID`, `ANTHROPIC_STRONG_MODEL`, `ANTHROPIC_WEAK_MODEL`.

---

## Dataset

**BFCL-V3** (Berkeley Function Calling Leaderboard v3) — multi-turn tool use test cases.  
Source: [gorilla-llm/Berkeley-Function-Calling-Leaderboard](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard) on HuggingFace.
