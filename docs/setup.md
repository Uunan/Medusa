# M1 kurulumu

Proje kökünde yerel kaynak dizinleri gemma-2-2b-it ve qwen3.5-2b olmalı. Aşağıdaki işlem yalnızca kod ve araç bağımlılıklarını indirir. Ara kopyalar için 15 GiB boş alan ayırın. Yeni bir çalışma dizininde çalıştırın.

```sh
mkdir -p .local
git clone https://github.com/ggml-org/llama.cpp .local/llama
git -C .local/llama checkout 868803eb50d0c014f8c68a6ab94a877e90920416
cmake -S .local/llama -B .local/llama/build -DGGML_METAL=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build .local/llama/build --target llama -j5
python3 -m venv .local/env
.local/env/bin/pip install torch==2.11.0 transformers==5.27.1 sentencepiece protobuf safetensors numpy
sh examples/cc.sh examples/quant.c -o .local/quant
bash examples/prepare.sh
cargo run --release --example inspect -- gemma-2-2b-it qwen3.5-2b
cargo test --release
cargo build --release
for name in gemma qwen; do target/release/medusa "$name" > "reports/$name.jsonl"; done
python3 benchmarks/report.py gemma qwen > reports/baseline_report.md
```

Python yalnızca çevrimdışı ağırlık hazırlama ve sonuç analizi için kullanılır. Qwen görsel kodlayıcısı ve MTP dalı bu metin deneyinde kapalı. Model lisansları ayrı geçerlidir.

## Yeniden ölçüm

`cargo run --release --example plan` yerel profilleri keşfeder. İki GGUF hazırken `bash benchmarks/repeat.sh` testler, iki temel koşu, kalibrasyon, iki birleşik koşu, üç küçük kontrol ve müdahale testini bir kez sırayla çalıştırır. Çıktılar yeni bir `.local/run.*` dizinine gider. Sürüm kontrolündeki sonuçlar korunur. Tekrar koşusunda model dosyaları sembolik bağ ile kullanılır. Başarısız bir komut döngüyü durdurur. Ham ölçümler üretilir, yorumlar otomatik yenilenmez.
