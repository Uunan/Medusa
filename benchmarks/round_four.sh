#!/bin/bash
# Reproducible Round 4 evaluation script:
# Runs calibration (if missing), verifies specialist early-exit, and runs Round 4 profiles
# with matched zero-transfer and norm-matched mismatch controls on DEV-60, FRESH-27, and BLIND-60.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD

cargo fmt --check
cargo test --release
cargo build --release
.local/env/bin/python tests/calibration.py
.local/env/bin/python tests/round_four_calibration.py

if [ ! -s .local/layers_v2.bin ]; then
  unset MEDUSA_PANEL MEDUSA_PROBE MEDUSA_FRESH MEDUSA_BLIND
  target/release/medusa collect-layers > .local/collect_layers.out 2> .local/collect_layers.log
fi
if [ ! -s .local/bridge-v2-late-gemma.json ] || [ ! -s .local/semantic-router.json ]; then
  .local/env/bin/python -u research/analyze_layers.py --export > .local/analyze_layers.txt
fi

work=$(mktemp -d "$root/.local/round4-run.XXXXXX")
echo "Results in $work"
mkdir -p "$work/dev" "$work/fresh" "$work/blind"

unset MEDUSA_PANEL MEDUSA_PROBE MEDUSA_FRESH MEDUSA_BLIND

# Run full BLIND-60 matrix (reference + Round 4 + zero & mismatch controls)
for m in gemma qwen specialist specialist-control specialist-fast \
         sem-pull-control sem-pull sem-pull-mismatch \
         sem-fusion sem-fusion-mismatch \
         medusa-v2 medusa-v2-mismatch \
         dual-qwen dual-qwen-mismatch; do
  echo "[BLIND-60] $m" >&2
  MEDUSA_BLIND=1 target/release/medusa "$m" > "$work/blind/$m.jsonl" 2> "$work/blind/$m.log"
done

.local/env/bin/python benchmarks/round_four_compare.py "$work/blind" \
  gemma qwen specialist specialist-control specialist-fast \
  sem-pull-control sem-pull sem-pull-mismatch \
  sem-fusion sem-fusion-mismatch \
  medusa-v2 medusa-v2-mismatch \
  dual-qwen dual-qwen-mismatch \
  --csv "$work/blind/comparison.csv" > "$work/blind/summary.md"
cat "$work/blind/summary.md"
