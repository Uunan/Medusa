#!/bin/bash
# One bounded replication in a fresh directory. No downloads or model conversion.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
test -s .local/gemma.gguf
test -s .local/qwen.gguf
cargo test --release
cargo build --release
.local/env/bin/python tests/calibration.py
work=$(mktemp -d "$root/.local/run.XXXXXX")
echo "Saving results in $work"
cd "$work"
mkdir reports .local
for model in gemma qwen; do
    ln -s "$root/.local/$model.gguf" ".local/$model.gguf"
done
bin="$root/target/release/medusa"
py="$root/.local/env/bin/python"
bench="$root/benchmarks"
unset MEDUSA_PANEL
run() {
    echo "Running $1"
    "$bin" "$1" > "reports/$1.jsonl" 2> ".local/$1.log"
    test "$(wc -l < "reports/$1.jsonl")" -eq 60
}
run gemma
run qwen
"$py" "$bench/report.py" gemma qwen >reports/baseline_report.md
"$bin" align >reports/alignment.jsonl 2>.local/align.log
"$bin" collect >.local/hidden.jsonl 2>.local/collect.log
"$py" "$root/research/calibrate.py" >reports/experiment_002.md
run medusa
for name in control bounded-ridge orthogonal; do
    MEDUSA_PANEL=1 "$bin" "$name" >"reports/${name}_panel.jsonl" 2>".local/$name.log"
done
run bounded-cca
"$bin" verify >reports/intervention.jsonl 2>.local/verify.log
"$bin" collect-reverse >.local/reverse-hidden.jsonl 2>.local/reverse-hidden.log
"$py" "$root/research/calibrate.py" --reverse >reports/experiment_006.md
run reverse
"$py" "$bench/panel.py" >reports/experiment_004.md
"$py" "$bench/categories.py" gemma qwen medusa bounded-cca reverse
"$py" "$bench/report.py" gemma qwen medusa bounded-cca reverse >reports/comparison.md
"$py" "$bench/compare.py" medusa bounded-cca reverse >>reports/comparison.md
cat reports/comparison.md
