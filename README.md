# Medusa

Gemma 2 2B IT ile Qwen 3.5 2B arasında çift yönlü artık durum aktarımını ölçen deneysel Rust motoru. Rust iki hesap grafiğini yönetir. llama.cpp yerel Q4_K_M ağırlıklarını çalıştırır. Tek çıktı Qwen'den gelir.

[Kurulum](docs/setup.md) · [Mimari](docs/architecture.md) · [Araştırma](research/methods.md) · [Tensor envanteri](reports/inventory.jsonl)

## Kullanım

Kurulumdan sonra her komutu proje kökünde çalıştırın. İki modelin orijinal dosyaları ve yerel kalibrasyon dosyaları depoya dahil değildir.

```sh
target/release/medusa align > reports/alignment.jsonl
target/release/medusa collect > .local/hidden.jsonl
.local/env/bin/python research/calibrate.py > reports/experiment_002.md
target/release/medusa medusa "Özyineleme nasıl çalışır?"
```

Soru verilmediğinde yerleşik 60 görev çalışır. Örnek tek bir karşılaştırma için aşağıdadır.

```sh
target/release/medusa medusa > reports/medusa.jsonl
python3 benchmarks/report.py gemma qwen medusa
```

`control` sıfır kazanç, `ridge`, `orthogonal` ve `cca` birim kazanç, `medusa` iki kat ridge kazancı kullanır. İki yön için ayrı dönüşümler vardır. 40 kısa örnekle kalibrasyon, ön eğitim veya ağırlık birleştirme yapmaz. Makinede Metal komut kuyruğu açılamadığından CPU seçilmiştir. Kullanım macOS arm64 üzerinde denenmektedir. Deneysel CLI 3800 giriş token'ı ve tek soruda 240 çıktı token'ı ile sınırlıdır.

MIT lisansı burada yazılan koda aittir. Model ve üçüncü taraf yazılım lisansları ayrıca geçerlidir.

## Kontrollü denemeler

`bounded-ridge` ve `bounded-cca` her aktarım vektörünü ilgili hedef katmanın kalibrasyon örneklerindeki medyan L2 normunun %20'siyle sınırlar. Anlık oran bu nedenle %20'den farklı olabilir. Hızlı kontrol için `MEDUSA_PANEL=1` her kategorinin ilk sorusunu çalıştırır. Bu çıktıyı 60 satırlık tam koşularla karıştırmayın.

```sh
MEDUSA_PANEL=1 target/release/medusa control > reports/control_panel.jsonl
target/release/medusa bounded-cca > reports/bounded-cca.jsonl
python3 benchmarks/report.py gemma qwen medusa bounded-cca
python3 benchmarks/compare.py medusa bounded-cca
```
