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
  - Strong model (Claude Opus 4.6)  →  successful trajectories
  - Weak model (Claude Haiku 4.5)   →  organic failures (realism baseline)
       |
       v
[Stage 2: Error Injection]
  - Zero-shot prompting
  - Few-shot in-context learning
  - Chain-of-thought counterfactual synthesis
       |
       v
[Stage 3: Evaluation]
  - Realism:       Can a judge LLM tell synthetic from genuine failures?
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
│   ├── evaluate.py      # Local BFCL evaluation, build canonical dataset
│   ├── inject.py        # Stage 2: mutate successful trajectories into failures
│   ├── judge.py         # Stage 3: LLM judge for realism + detectability
│   ├── schema.py        # Pydantic models + dataset validator
│   ├── stackai.py       # Stack AI API bridge
│   └── view.py          # Generate HTML viewer for trajectories
├── scripts/
│   ├── build_dataset.sh    # Stages 1–2: collect + evaluate
│   └── run_experiment.sh   # Full pipeline: collect → inject → judge
├── data/                # Created at runtime
│   ├── raw/             # Downloaded BFCL-V3 test cases
│   ├── trajectories/
│   │   ├── successful/            # Strong model trajectories
│   │   ├── organic_failures/      # Weak model trajectories
│   │   └── synthetic_failures/    # Injected failure trajectories
│   │       ├── opus_4_6__zero_shot/
│   │       ├── opus_4_6__few_shot/
│   │       └── opus_4_6__cot/
│   └── processed/
│       ├── dataset.jsonl          # Canonical organic dataset
│       ├── dataset_stats.json     # Aggregate counts
│       └── judge_scores.json      # Realism + detectability scores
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

All model inference goes through [Stack AI](https://www.stack-ai.com). Optionally, the Anthropic SDK can be used directly for Stage 1 collection.

```bash
# Stack AI (required for injection + judging)
STACKAI_TOKEN=your-stackai-bearer-token-here
STACKAI_RUN_ID=your-run-id-here

# Anthropic SDK (optional — used for Stage 1 collection if set)
ANTHROPIC_API_KEY=sk-ant-...
```

See `.env.example` for the full list of per-model endpoint IDs.

---

## Running the Pipeline

### Full experiment (collect → inject → judge)

```bash
./scripts/run_experiment.sh
```

### Dry run (first 10 test cases — use this to verify setup)

```bash
./scripts/run_experiment.sh --dry-run
```

### Individual steps

```bash
# 1. Download BFCL-V3 test cases
python src/collect.py --download-only

# 2. Run strong model (successful trajectories)
python src/collect.py --role strong
python src/collect.py --role strong --limit 10   # dry run

# 3. Run weak model (organic failures)
python src/collect.py --role weak

# 4. Evaluate trajectories + build canonical dataset
python src/evaluate.py

# 5. Inject synthetic failures (all 3 strategies)
python src/inject.py --strategy all --model opus_4_6
python src/inject.py --strategy cot --model opus_4_6 --limit 10   # dry run

# 6. Judge realism + detectability
python src/judge.py
python src/judge.py --limit 50   # stop after 50 trajectories

# 7. Validate output schema
python src/schema.py --validate data/processed/dataset.jsonl

# 8. View trajectories in browser
python src/view.py
```

---

## Output Format

### `data/processed/dataset.jsonl`

One JSON record per line (organic data only — successful and organic failure trajectories). Schema enforced by Pydantic models in `src/schema.py`.

```jsonc
{
  "id": "multi_turn_base_0",
  "source": "strong_model",          // or "weak_model"
  "model": "claude-opus-4-6",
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
    "collection_timestamp": "2026-...",
    "temperature": 0.0,
    "bfcl_eval_output": {...}
  }
}
```

### `data/processed/judge_scores.json`

Realism and detectability scores for all judged trajectories.

### Synthetic trajectory files

Each file in `data/trajectories/synthetic_failures/{model}__{strategy}/` contains the mutated trajectory plus metadata:

```jsonc
{
  "tc_id": "multi_turn_base_0",
  "injection_model": "opus_4_6",
  "injection_strategy": "cot",
  "injected_turn_index": 2,
  "injected_error_type": "wrong_parameter_value",
  "injection_timestamp": "2026-...",
  "turns": [...],
  "original_turn": {...}   // preserved for diff/analysis
}
```

---

## Models

| Role | Model |
|---|---|
| Strong (success generator) | Claude Opus 4.6 (`opus_4_6` via Stack AI) |
| Weak (failure generator) | Claude Haiku 4.5 (`haiku_4_5` via Stack AI) |
| Injector | Claude Opus 4.6 (`opus_4_6` via Stack AI) |
| Judge | GPT-4o Pro (`gpt_5_4_pro` via Stack AI) |

Override model defaults via environment variables — see `.env.example`.

---

## Dataset

**BFCL-V3** (Berkeley Function Calling Leaderboard v3) — multi-turn tool use test cases.  
Source: [gorilla-llm/Berkeley-Function-Calling-Leaderboard](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard) on HuggingFace.
