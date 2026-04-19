#!/usr/bin/env bash
# End-to-end pipeline: download → generate → evaluate → build dataset
# Usage:
#   ./scripts/build_dataset.sh          # full run
#   ./scripts/build_dataset.sh --dry-run # first 10 test cases only
set -euo pipefail

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=1
    echo "=== DRY RUN MODE (first 10 test cases) ==="
fi

LIMIT_FLAG=""
if [[ $DRY_RUN -eq 1 ]]; then
    LIMIT_FLAG="--limit 10"
fi

echo ""
echo "=== Step 1: Install dependencies ==="
pip install -q -r requirements.txt

echo ""
echo "=== Step 2: Download BFCL-V3 test cases ==="
if [[ -f "data/raw/BFCL_v3_multi_turn_base.json" ]]; then
    echo "  Already downloaded, skipping."
else
    python src/collect.py --download-only
fi

echo ""
echo "=== Step 3: Collect successful trajectories (strong model) ==="
python src/collect.py --role strong $LIMIT_FLAG

echo ""
echo "=== Step 4: Collect organic failures (weak model) ==="
python src/collect.py --role weak $LIMIT_FLAG

echo ""
echo "=== Step 5: Run BFCL evaluator + build canonical dataset ==="
DRY_FLAG=""
if [[ $DRY_RUN -eq 1 ]]; then
    DRY_FLAG="--dry-run"
fi
python src/evaluate.py $DRY_FLAG

echo ""
echo "=== Step 6: Validate final dataset ==="
python src/schema.py --validate data/processed/dataset.jsonl

echo ""
echo "=== Done ==="
echo "Deliverables:"
echo "  data/processed/dataset.jsonl"
echo "  data/processed/dataset_stats.json"
