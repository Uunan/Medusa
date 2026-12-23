#!/bin/bash
set -eu
export HF_HUB_OFFLINE=1
for name in gemma qwen; do
    extra=""
    case "$name" in
        gemma) source_dir=gemma-2-2b-it ;;
        qwen) source_dir=qwen3.5-2b; extra="--no-mtp" ;;
    esac
    dst=".local/$name.gguf"
    if test -e "$dst"; then
        echo "Keeping existing $dst"
        continue
    fi
    # Preserve previous artifacts. Publish only after the quantizer succeeds.
    staging=$(mktemp -d ".local/$name.XXXXXX")
    .local/env/bin/python .local/llama/convert_hf_to_gguf.py "$source_dir" \
        $extra --outfile "$staging/fp.gguf" --outtype f16 >"$staging/convert.log" 2>&1
    .local/quant "$staging/fp.gguf" "$staging/q4.gguf" >"$staging/quant.log" 2>&1
    mv -n "$staging/q4.gguf" "$dst"
done
