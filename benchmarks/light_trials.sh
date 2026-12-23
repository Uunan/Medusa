#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
cargo test --release
cargo build --release
work=$(mktemp -d "$root/.local/light-run.XXXXXX")
echo "Results in $work"
cd "$work"
mkdir -p reports/fresh .local
for file in gemma.gguf qwen.gguf ridge.json reverse-ridge.json; do
 test -s "$root/.local/$file"
 ln -s "$root/.local/$file" ".local/$file"
done
unset MEDUSA_PANEL MEDUSA_PROBE MEDUSA_FRESH
for m in gemma qwen light; do cp "$root/reports/$m.jsonl" reports/; done
for m in adaptive specialist; do
 "$root/target/release/medusa" "$m" >"reports/$m.jsonl" 2>".local/$m.log"
done
for m in gemma qwen light adaptive specialist specialist-control; do
 MEDUSA_FRESH=1 "$root/target/release/medusa" "$m" >"reports/fresh/$m.jsonl" 2>".local/fresh-$m.log"
done
python3 "$root/benchmarks/light_compare.py" >reports/results.md
cat reports/results.md
