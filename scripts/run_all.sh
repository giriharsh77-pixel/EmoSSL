#!/usr/bin/env bash
# Runs notebook 01 (baseline + first WavLM models), then notebook 02 (improved variants + final comparison),
# headless, sharing one results folder. Re-running skips every fold that is already finished.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export SER_DATA_DIR="${SER_DATA_DIR:-$ROOT/data}"
export SER_OUT_DIR="${SER_OUT_DIR:-$ROOT/results}"
mkdir -p "$SER_DATA_DIR" "$SER_OUT_DIR" "$ROOT/executed"

echo "data:    $SER_DATA_DIR"
echo "results: $SER_OUT_DIR"

for nb in 01_baseline_and_wavlm_v1 02_improved_wavlm_v2; do
  echo "=== running $nb ($(date)) ==="
  jupyter nbconvert --to notebook --execute \
    --ExecutePreprocessor.timeout=-1 \
    --output-dir "$ROOT/executed" "$ROOT/notebooks/$nb.ipynb"
done

echo "=== done ($(date)) ==="
echo "Main table: $SER_OUT_DIR/comparison_v2_ravdess_actor.csv"
echo "Ablation:   $SER_OUT_DIR/ablation_v2_ravdess_actor.csv"
echo "Executed notebooks (with all printed output): $ROOT/executed/"
