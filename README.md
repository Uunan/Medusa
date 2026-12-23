# Medusa

**Önerilen profil · Specialist** — [Güncel rapor](rapor.md) · [Kurulum ve tekrarlama](docs/light_trials.md) · [Yeni sorularda yanıtlar](reports/fresh/light_comparison.csv)

Specialist 60 soruda 34 (%56,67), 27 yeni kısa soruda 16 (%59,26) doğru aldı. Yönlendirme kuralı teknik sorularda Qwen'i, diğer sorularda Gemma'yı çıktı modeli olarak seçer. Her iki yönde ayrı kalibrasyon gerekir.

```sh
target/release/medusa specialist "Rust ile bir dosya nasıl okunur?"
```

## Önceki ölçümler

İkinci seride Light 31/60, Gemma tek başına 32/60 aldı. [İkinci seri raporu](reports/experiment_009.md)

**İkinci seri** · [Sırayla token üretimi](reports/experiment_007.md) · [Yeni köprüler ve karşılaştırma](reports/experiment_008.md) · [Soru bazında sonuçlar](reports/paired.csv) · [Çalıştırma](docs/round_two.md)

Sırayla üretimde Gemma başlarsa 23/60, Qwen başlarsa 19/60 ölçüldü. Yeni `consensus` köprüsü 30/60 ile önceki `reverse` sonucunu eşitledi ve ortalama daha uzun sürdü. İki sıralı mod da Medusa köprüsünden bağımsızdır.

**İlk sonuçlar** · [Final raporu](reports/final_report.md) · [Temel ölçümler](reports/baseline_report.md) · [İki yönlü müdahale testi](reports/experiment_005.md)

60 soruda Gemma 32, Qwen 27, en iyi birleşik profil `reverse` 30 doğru aldı. Aktarımın iki hesap grafiğini de değiştirdiği ölçüldü. En iyi tek modelin doğruluğu aşılamadı. `medusa` komut adı ilk yüksek kazançlı deneyi yeniden üretir.

Gemma 2 2B IT ile Qwen 3.5 2B arasında çift yönlü artık durum aktarımını ölçen deneysel Rust motoru. Rust iki hesap grafiğini yönetir. llama.cpp yerel Q4_K_M ağırlıklarını çalıştırır. Köprülü profillerde tek çıktı Qwen veya Gemma başlığından gelir.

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

### Ters yön ve müdahale doğrulaması

```sh
target/release/medusa verify > reports/intervention.jsonl
target/release/medusa collect-reverse > .local/reverse-hidden.jsonl
.local/env/bin/python research/calibrate.py --reverse > reports/experiment_006.md
target/release/medusa reverse "Neden gökyüzü mavidir?"
```

`reverse` çıktıyı Gemma ile üretir. `verify` Qwen çıkışlı sınırlı CCA için iki aktarım yönünü bağımsız açıp kapatır ve logit farklarını kaydeder. Tam bir tekrar için [yönergeleri](docs/setup.md) izleyin.
