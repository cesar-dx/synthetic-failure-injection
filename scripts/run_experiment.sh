#!/usr/bin/env bash
# Full experiment pipeline:
#   collect → evaluate → inject (all 9 model/strategy combos) → judge
#
# Usage:
#   ./scripts/run_experiment.sh              # full run (~800 test cases)
#   ./scripts/run_experiment.sh --dry-run    # 10 test cases per stage (verify setup)
set -euo pipefail

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=1
    echo "=== DRY RUN MODE (first 10 test cases per stage) ==="
fi

LIMIT_FLAG=""
DRY_FLAG=""
JUDGE_LIMIT=""
if [[ $DRY_RUN -eq 1 ]]; then
    LIMIT_FLAG="--limit 10"
    DRY_FLAG="--dry-run"
    JUDGE_LIMIT="--limit 30"
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# ---------------------------------------------------------------------------
# Virtual environment setup (handles Homebrew / PEP 668 externally-managed Python)
# ---------------------------------------------------------------------------
VENV="$ROOT/.venv"
if [[ ! -f "$VENV/bin/python3" ]]; then
    echo ""
    echo "=== Creating virtual environment at .venv/ ==="
    python3 -m venv "$VENV"
fi
PY="$VENV/bin/python3"
PIP="$VENV/bin/pip"

# ---------------------------------------------------------------------------
echo ""
echo "=== Step 1: Install dependencies ==="
"$PIP" install -q -r requirements.txt

# ---------------------------------------------------------------------------
echo ""
echo "=== Step 2: Download BFCL-V3 test cases ==="
if [[ -f "data/raw/BFCL_v3_multi_turn_base.json" ]]; then
    echo "  Already downloaded, skipping."
else
    "$PY" src/collect.py --download-only
fi

# ---------------------------------------------------------------------------
echo ""
echo "=== Step 3: Collect successful trajectories (Claude Sonnet 4.6) ==="
"$PY" src/collect.py --role strong $LIMIT_FLAG

# ---------------------------------------------------------------------------
echo ""
echo "=== Step 4: Collect organic failures (Claude Haiku) ==="
"$PY" src/collect.py --role weak $LIMIT_FLAG

# ---------------------------------------------------------------------------
echo ""
echo "=== Step 5: Run BFCL evaluator + build canonical dataset ==="
"$PY" src/evaluate.py $DRY_FLAG

# ---------------------------------------------------------------------------
echo ""
echo "=== Step 6: Validate dataset schema ==="
"$PY" src/schema.py --validate data/processed/dataset.jsonl

# ---------------------------------------------------------------------------
echo ""
echo "=== Step 7: Inject synthetic failures — all 9 model/strategy combos ==="
echo "    Models:     gpt_5_4_pro, sonnet_4_6, opus_4_6"
echo "    Strategies: zero_shot, few_shot, cot"
"$PY" src/inject.py --strategy all --model all $LIMIT_FLAG

# ---------------------------------------------------------------------------
echo ""
echo "=== Step 8: Judge all trajectories for realism + detectability ==="
echo "    Judge model: gpt_5_4_pro"
"$PY" src/judge.py $JUDGE_LIMIT

# ---------------------------------------------------------------------------
echo ""
echo "=== Done ==="
echo ""
echo "Deliverables:"
echo "  data/processed/dataset.jsonl                 — canonical BFCL trajectories"
echo "  data/processed/dataset_stats.json            — success/failure counts"
echo "  data/trajectories/synthetic_failures/        — 9 injection configurations"
echo "  data/processed/judge_scores.json             — realism + detectability metrics"
echo ""
echo "Key results:"
echo "  $PY -c \""
echo "    import json; d = json.load(open('data/processed/judge_scores.json'))"
echo "    m = d['aggregate_metrics']['overall']"
echo "    print('Realism accuracy:', m.get('realism_accuracy'))"
echo "    print('Detectability type acc:', m.get('detectability_type_accuracy'))"
echo "  \""
