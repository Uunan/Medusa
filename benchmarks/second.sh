#!/bin/bash
# Isolated replication. Use previously measured baseline answers as references.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
cargo test --release
cargo build --release
for f in gemma.gguf qwen.gguf reverse-hidden.jsonl reverse-ridge.json; do test -s ".local/$f"; done
work=$(mktemp -d "$root/.local/second.XXXXXX")
echo "Results in $work"
cd "$work"
mkdir .local reports
for f in gemma.gguf qwen.gguf reverse-hidden.jsonl reverse-ridge.json; do
    ln -s "$root/.local/$f" ".local/$f"
done
for n in gemma qwen reverse; do cp "$root/reports/$n.jsonl" reports/; done
unset MEDUSA_PANEL MEDUSA_PROBE
bin="$root/target/release/medusa"
bench="$root/benchmarks"
for n in alt-g alt-q; do
    "$bin" "$n" >"reports/$n.jsonl" 2>".local/$n.log"
done
python3 "$bench/report.py" gemma qwen alt-g alt-q >reports/alternating.md
python3 "$bench/turns.py" >>reports/alternating.md
for n in attention innovation; do
    MEDUSA_PANEL=1 "$bin" "$n" >"reports/${n}_panel.jsonl" 2>".local/$n.log"
done
"$bin" consensus >reports/consensus.jsonl 2>.local/consensus.log
for n in reverse-control light; do
    MEDUSA_PROBE=1 "$bin" "$n" >"reports/${n}_probe.jsonl" 2>".local/$n.log"
done
"$bin" light >reports/light.jsonl 2>.local/light.log
python3 "$bench/report.py" gemma qwen reverse alt-g alt-q consensus light >reports/bridge.md
python3 "$bench/round_two.py" >>reports/bridge.md
cat reports/bridge.md
