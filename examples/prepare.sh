set -e
export HF_HUB_OFFLINE=1
for name in gemma qwen;do
opt=""; if [ "$name" = qwen ];then opt=--no-mtp;fi
.local/env/bin/python .local/llama/convert_hf_to_gguf.py "$name"* $opt --outfile .local/$name.fp.gguf --outtype f16 >.local/$name.log 2>&1
.local/quant .local/$name.fp.gguf .local/$name.gguf >.local/$name.quant 2>&1
done
