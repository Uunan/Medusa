<div align="center">
  <img src="medusa.png" alt="Medusa" width="260" />
  <h1>Medusa</h1>
</div>

**Gemma 2 2B IT ve Qwen 3.5 2B arasında çift yönlü gizli durum aktarımı yapan deneysel Rust çıkarım motoru.** İki model aynı soruyu işler. Birinin ara katmanındaki bilgi diğerinin hesaplamasına girer ve geri döner. Specialist profilinde tek bir model ortak hesaplamanın ardından yanıtı üretir.

[Son rapor](rapor.md) · [4. seri kanıtları](reports/round_four/) · [60 sorunun yanıtları](reports/light_comparison.csv) · [27 yeni sorunun yanıtları](reports/fresh/light_comparison.csv) · [60 kör soru](benchmarks/blind.tsv) · [Araştırma notları](research/methods.md) · [Kurulum](#kurulum) · [Sonraki ajan için devir notları](#sonraki-ajan-için-devir-notları)

> **24 Aralık 2026 · Önerilen ana sürüm `sem-fusion` · Korunan 3. seri referansı `specialist`**
> 3 kümede toplam **147 soruda** (`DEV-60 + FRESH-27 + BLIND-60`): **`sem-fusion`** (semantik gizli-durum yönlendirici + tam UTF-8 çapraz-tokenizer önek füzyonu) **84/147 (%57,14)** alarak **3/3 kümede de en yüksek puanı** elde etti (`35/60`, `17/27`, `32/60`) ve hem korunan referans `specialist`’i (**81/147 · %55,10**) hem kendi sıfır-aktarım kontrolünü (`sem-pull-control`, **79/147 · `+5 / -0`**) geçti.
> Yönlendirmesiz sabit Qwen alıcısı (`dual-qwen-a0`) **77/147 (%52,38)** ile tek Qwen’e (`70/147`) `+7` ekledi ve tek Gemma’yı (`76/147`) geçti. Donör erken çıkış (`specialist-fast`) bit-özdeş `0.00e+00` farkla TTFT’yi %12,5–27,9 düşürdü; semantik yönlendirici kör kümede 15/15 adversarial tuzağı doğru sınıflandırdı (**%98,3** vs anahtar kelime %73,3).

## Projeyi devralırken

1. [Güncel sonuçları](rapor.md) ve [4. seri kanıtlarını](reports/round_four/) okuyun. `specialist` ve `specialist-control` 3. seri referansı olarak korunur; ana önerilen sürüm `sem-fusion`’dur.
2. `git status -sb` ile yerel değişiklikleri kontrol edin. Hazır çalışma alanında aşağıdaki hızlı başlangıcı kullanın. Temiz bir klonda önce [kurulum](#kurulum) gerekir.
3. Yeni bir yöntem deneyecekseniz `sem-fusion`, `specialist` ve bunların **sıfır-aktarım (`*-control`) ile eşleşmemiş donör (`*-mismatch`)** kontrollerini **aynı sorularla** karşılaştırın.
4. Sonuçları ayrı bir klasöre yazın. [Tekrar betikleri](#deneyleri-yeniden-çalıştırma) önceki kanıtları korur.

### Hazır çalışma alanında hızlı başlangıç

Komutları depo kökünden çalıştırın. Göreli dosya yolları çalışma dizinine göre çözülür.

```bash
git status -sb
git log -1 --oneline
ls -lh .local/{gemma.gguf,qwen.gguf,semantic-router.json,bridge-v2-late-gemma.json,bridge-v2-late-qwen.json}
cargo fmt --check
cargo test --release
cargo build --release
target/release/medusa sem-fusion "Rust dilinde üç elemanlı bir dizi örneği ver."
# Referans 3. seri profili (değiştirilmeden korundu):
target/release/medusa specialist "Rust dilinde üç elemanlı bir dizi örneği ver."
```

Çalıştırılabilir dosyanın adı `medusa`, ilk argüman profil adıdır. **Ana sürüm `medusa sem-fusion`**, korunan 3. seri referansı `medusa specialist`, eski yüksek kazançlı ridge deneyi `medusa medusa`’dır. Tek soruyu tırnak içinde tek argüman olarak verin. Soru verilmezse çıkarım profilleri test kümesini çalıştırır. Standart çıktı yanıt veya JSONL, standart hata akışı llama.cpp günlükleridir.

## Sonuçlar nasıl okunmalı?

| Sistem | DEV-60 | FRESH-27 | BLIND-60 (kör) | **Toplam (147)** | Not |
|---|---:|---:|---:|---:|---|
| Gemma (tek model) | 32 · %53,33 | 14 · %51,85 | 30 · %50,00 | 76 · %51,70 | Tek model referansı |
| Qwen (tek model) | 27 · %45,00 | 14 · %51,85 | 29 · %48,33 | 70 · %47,62 | En hızlı tek model |
| `dual-qwen-a0` | 30 · %50,00 | 17 · %62,96 | 30 · %50,00 | 77 · %52,38 | Sabit Qwen (**+7**, yönlendirme yok) |
| `sem-pull-control` | 34 · %56,67 | 15 · %55,56 | 30 · %50,00 | 79 · %53,74 | Semantik yönlendirici, 0 aktarım |
| `sem-pull` | 32 · %53,33 | 16 · %59,26 | 30 · %50,00 | 78 · %53,06 | Saf gizli çekme (`FRESH` novel `[7]`) |
| Specialist (ref) | 34 · %56,67 | 16 · %59,26 | 31 · %51,67 | 81 · %55,10 | Korunan 3. seri referansı |
| `medusa-v2` | 34 · %56,67 | **17 · %62,96** | 31 · %51,67 | 82 · %55,78 | Gizli çekme + önek füzyonu (`mm` 75) |
| **`sem-fusion` (ana)** | **35 · %58,33** | **17 · %62,96** | **32 · %53,33** | **84 · %57,14** | **3/3 kümede 1. · `+5 / -0` vs kontrol** |

**`sem-fusion` üç kümenin tamamında hem tek modelleri hem referans `specialist`’i hem kendi sıfır-aktarım kontrolünü geçti.** İlk 3 serinin hız/RSS ve Light/Adaptive karşılaştırma tabloları [rapor.md](rapor.md) içinde korunmaktadır.

### Kazancın kaynağı

| Soru | Geliştirme kümesi | Yeni kısa sorular |
|---|---:|---:|
| Gemma / Qwen çıktı modeli olarak kaç kez seçildi? | 36 / 24 | 15 / 12 |
| Seçilen tek modelin arşivlenmiş cevabı kaç kez doğruydu? | 34/60 | 15/27 |
| Specialist ile kaç ham yanıt değişti? | 3 | 2 |
| Specialist ile kaç doğruluk sonucu değişti? | 0 | 1 |
| İki bağımsız modelin de kaçırdığı kaç soru çözüldü? | 0 | 0 |

İlk satırlardaki köprüsüz karşılaştırma, her soruda seçilen modelin bağımsız koşu kaydından hesaplandı. Ek olarak 27 soruda **aynı iki model ve aynı işlem sırasıyla**, yalnızca iki aktarım vektörü sıfırlanarak [gerçek kontrol koşusu](reports/fresh/specialist-control.jsonl) yapıldı. Kontrol 15/27 aldı.

**Tek farkı oluşturan örnek** yeni kümenin 20 numaralı sorusuydu. İstenen ifade, x ve y toplamının üç katıydı. Qwen tek başına `3*x+y`, Gemma tek başına `(x+y)*3` üretti. Specialist, Qwen’i çıktı modeli olarak seçti ve `3*(x+y)` üretti. Aktarım kapatılınca puan kayboldu. Bu örnek köprünün bir cevabı düzeltebildiğini gösteriyor. İki modelin de bilmediği bir cevabın üretildiğini göstermiyor.

İlk 60 soruda 21 soruyu iki model de, 11 soruyu yalnız Gemma, 6 soruyu yalnız Qwen çözdü. Geriye 22 ortak yanlış kaldı. **38/60 (%63,33)**, doğru modeli her soru için önceden bilerek bağımsız cevaplardan seçim yapmanın sonucudur. Ölçülmüş bir çalışma profili veya ortak akıl yürütmenin teorik sınırı olarak kullanılmamalıdır.

## Mimari

### Gerçek modeller ve müdahale noktaları

[Envanter](reports/inventory.jsonl) yerel `config.json` dosyalarıyla safetensors başlıklarından çıkarıldı. [Kayıt modülü](src/lib.rs) şekilleri, katman sayılarını ve son veri ofsetini denetler. Bu denetim dosya içeriğinin tamamını doğrulayan bir checksum sağlamaz.

| Özellik | Gemma 2 2B IT | Qwen 3.5 2B |
|---|---:|---:|
| Config mimarisi | `Gemma2ForCausalLM` | `Qwen3_5ForConditionalGeneration` |
| Metin blokları | 26 | 24 |
| Gizli boyut | 2304 | 2048 |
| FFN ara boyutu | 9216 | 6144 |
| Embedding matrisi | 256000 × 2304 | 248320 × 2048 |
| Dikkat yapısı | Pencereli ve tam | 18 doğrusal, 6 tam |
| Sorgu / KV başlığı, tam dikkat | 8 / 4 | 8 / 2 |
| Yönlendirilen MoE uzmanı | Yok | Yok |

Her iki metin omurgasında yoğun MLP blokları var. Qwen’in görsel ve MTP dalları deneylere dahil edilmedi. Farklı genişlikler ve dikkat yapıları nedeniyle doğrudan ağırlık ortalaması, uzman nakli veya ortak KV belleği kullanılmadı. Özgün ağırlıklar donuk kaldı. [Araştırma karşılaştırması](research/methods.md) BLaMMoE, MergeME, Mixture of Thoughts ve diğer yaklaşımların bu model çiftiyle ilişkisini açıklıyor.

### Specialist bir soruyu nasıl işler?

```mermaid
flowchart TD
    P["Kullanıcı istemi"] --> R["Rust yönlendirici"]
    R --> A["A · çıktı modeli"]
    R --> B["B · yardımcı model"]
    A --> X["A · blok 10 durumunu oku"]
    X --> F["A → B dönüşümü"]
    B --> Y["B · blok 10 güncellemesi"]
    F --> Y
    Y --> Z["B · blok 16 durumunu oku"]
    Z --> G["B → A dönüşümü"]
    G --> W["A · son şablon tokenında blok 16 güncellemesi"]
    X -. "A kendi bağlamını saklar" .-> W
    W --> O["A · kalan bloklar ve tek yanıt"]
```

1. [Yönlendirici](src/router.rs) istemdeki teknik sözcükleri, `->` işaretini ve belirli sayı/işlem örüntülerini kontrol eder. Teknik istemlerde A genellikle Qwen, diğerlerinde Gemma olur. Kural cevap anahtarını, test kategorisini veya soru numarasını okumaz. Kod testlerindeki ortak Rust talimatı seçimi kolaylaştırır.
2. A kendi sohbet şablonunun son token’ından önce durur. Rust, sıfırdan sayılan 10. bloğun son satırını alır. A’nın önbelleği korunur.
3. A → B haritası bir güncelleme hesaplar. B, sorunun en fazla son **192 UTF-8 baytını** kendi şablonunda işler. Güncelleme B’nin 10. blok çıkışına eklenir. Rust 16. blok çıkışını okur. B’nin sonraki blokları bugün yine hesaplanır.
4. B → A haritası dönüş vektörünü hesaplar. A, son şablon token’ını işlerken 16. blok çıkışına bu vektörü ekler. Sonraki bloklar, token puanları ve önbellek bu değişiklikten etkilenebilir.
5. A, takip eden token’ları tek başına üretir. Specialist’te iki yönlü aktarım yalnızca istemin ilk işlenmesi sırasında çalışır. Her token için ikinci bir tam çıkarım yapılmaz.

A ve B değiştiğinde [zamanlayıcı](src/fusion_scheduler.rs) ile yönlendirici uygun harita çiftini de değiştirir. İki modelin de bellekte kalması gerekir. Ayrı ayrı tamamlanmış iki yanıt üretilmez.

### Dönüşüm ve kalibrasyon

[40 kısa kalibrasyon istemi](benchmarks/anchors.txt) iki modelde müdahalesiz çalıştırılır. Her istem için A10, B10, B16 ve A16 vektörleri toplanır. A10 → B10 ile B16 → A16 ayrı ayrı öğrenilir. Çıktı modelinin değişmesi, son şablon konumunu da değiştirir. Bu yüzden iki çalışma yönü için ayrı veri toplanır.

[Kalibrasyon betiği](research/calibrate.py) ilk 32 örnekle haritaları kurar, son 8 örnekte merkezlenmiş kosinüs ve göreli kare hatayı ölçer. Ardından çalışma haritalarını 40 örneğin tamamıyla yeniden hesaplar. Merkezleme sonrası en fazla 39 bağımsız yön kalır. Ridge, ölçekli ortogonal Procrustes ve düzenlenmiş CCA karşılaştırıldı. Ridge her iki çalışma yönünde en düşük doğrulama hatasını verdi. Küçük temsil hatası yüksek görev doğruluğunu garanti etmedi.

[Çalışma zamanında](src/hidden_state_bridge.rs) Rust kaynak ortalamasını çıkarır, vektörü düşük boyutlu tabana yansıtır ve hedef uzayında bir **fark vektörü** hesaplar. Specialist iki yönde de 0,0125 kazanç kullanır. Üst sınır, kalibrasyondaki hedef L2 normlarının medyanının %20’sidir. Tek bir sorudaki gerçek oran bu sınırdan farklı olabilir.

### İletişimi nasıl doğruladık?

[Deney 005](reports/experiment_005.md) ve [ham müdahale kayıtları](reports/intervention.jsonl) Qwen çıkışlı sınırlı CCA profilinde üç bağımsız istemi inceliyor. Her istem için dört kombinasyon çalıştırıldı.

- Qwen → Gemma açılınca Gemma’nın 16. blok durumu göreli L2 ölçüsünde %7,54–14,57 değişti.
- Dönüş kapalıyken bu değişim Qwen’in çıktı puanlarına yansımadı.
- Dönüş açıkken ileri yönü de açmak Qwen’in çıktı puanlarını %3,78–5,15 değiştirdi.

Bu ölçüm iki yönlü hesap bağımlılığını doğrular. Yüzdeler logit vektörlerindeki değişimi ifade eder. Specialist’in doğruluk kazanımı için yukarıdaki eşleştirilmiş kontroller kullanılmalıdır.

## Deney geçmişi

| Aşama | Ne denendi? | Sonuç ve karar |
|---|---|---|
| [001](reports/experiment_001.md) · [Temel ölçüm](reports/baseline_report.md) | Gerçek tensor incelemesi, yerel GGUF dönüşümü, CPU ölçümü | Metal komut kuyruğu açılamadı. 8 GiB bellekte iki yerel Q4_K_M kopyası kullanıldı. Gemma 32/60, Qwen 27/60. |
| [002](reports/experiment_002.md) · [003](reports/experiment_003.md) | Kapalı form hizalama ve Qwen çıkışlı yüksek kazançlı ridge | `medusa` 17/60. Dönüş güncellemesinin medyan normu alıcının %104’üne ulaştı. Kazancı sınırlama kararı buradan geldi. |
| [004](reports/experiment_004.md) · [005](reports/experiment_005.md) | Sıfır aktarım, Procrustes, sınırlı ridge ve CCA | On soruda kontrol 5, Procrustes 4, sınırlı ridge 5 doğru aldı. Tam testte `bounded-cca` 23/60. |
| [006](reports/experiment_006.md) · [İlk seri](reports/final_report.md) | Çıktı modeli Gemma oldu. Haritalar yeniden kuruldu. | `reverse` 30/60. Gemma’nın 6 ve 25 numaralı doğrularını kaybetti. |
| [007](reports/experiment_007.md) | Köprü olmadan her adımda model değiştirme | `alt-g` 23/60, `alt-q` 19/60. Başlangıç sırası 22 sorunun doğruluk sonucunu değiştirdi. |
| [008](reports/experiment_008.md) | Kalibrasyon örneklerine dikkat, tahmin edilebilir kısmı çıkarma, aday oylaması | `attention` ve `innovation` yalnız 10 soruda 5’er doğru aldı. `consensus` 30/60 ile Reverse’i eşitledi, daha uzun sürdü. |
| [009](reports/experiment_009.md) | Ters yön ridge kazancı 0,05’e düşürüldü. | `light` 31/60. Mantık sorusunu geri kazandı, İngilizce “seek” sorusunu kaybetti. |
| [Üçüncü seri](rapor.md) | Koşullu aktarım, yönlendirme ve sıfır aktarım kontrolü | `adaptive` 31/60, `specialist` 34/60. Yeni kümede sırasıyla 13/27 ve 16/27. |

### Sıralı token deneyi neden ayrı tutuluyor?

`alt-g` Gemma ile, `alt-q` Qwen ile başlar. Her model kendi KV önbelleğini korur. Üretilen parçanın baytları diğer tokenizer ile yeniden kodlanır ve çözülerek kontrol edilir. Bir parçanın karşı tarafta birden fazla girdi token’ı olması mümkündür. İlk bitiş kararı yanıtı durdurur. Gizli durum haritaları kullanılmaz.

[42 metinlik incelemede](reports/alignment.jsonl) 12 metnin token sınırları farklıydı. İki sıralı koşuda 793 görünür token aktarım hatası olmadan izlendi. Buna rağmen 50 numaralı soruda bir sıra `9154`, diğeri `9154 9154` üretti. Baytların korunması, devam ve bitiş kararlarının uyumlu olmasını sağlamadı. İkinci modelin ilk geçişi ikinci adıma kaldığı için toplam yanıt süresi daha anlamlıdır. Ayrıntılar [ikinci seri notlarında](docs/round_two.md).

## Kurulum

### Ortam ve dosyalar

Doğrulanan ortam macOS arm64, Apple M1, 8 GiB birleşik bellek ve dört CPU iş parçacığıdır. [build.rs](build.rs) Clang kullanır. Yerel bağlama ayarları macOS içindir. Linux, Windows, CUDA veya başka model çiftlerinde çalıştığı doğrulanmadı. [Yerel C katmanı](src/native.c) CPU seçer. Metal desteğiyle derlemek tek başına GPU çıkarımını açmaz.

Rust ve Cargo, Git, CMake, Clang ve Python 3.12 gerekir. Python ağırlık hazırlama, sayısal kalibrasyon ve ölçüm analizi içindir. Model çağrıları, yönlendirme, vektör dönüşümü ve üretim döngüsü Rust tarafından yönetilir. Aşağıdaki kurulum araç bağımlılıklarını edinir. Model ağırlıkları depoya dahil değildir.

```text
Medusa/
├── gemma-2-2b-it/              Yerel kaynak model
├── qwen3.5-2b/                 Yerel kaynak model
├── .local/
│   ├── llama/                  Sabitlenmiş llama.cpp kaynak ve derlemesi
│   ├── env/                    Python sanal ortamı
│   ├── gemma.gguf              Gemma Q4_K_M
│   ├── qwen.gguf               Qwen Q4_K_M
│   ├── hidden.jsonl            Qwen çıkışlı kalibrasyon durumları
│   ├── reverse-hidden.jsonl    Gemma çıkışlı kalibrasyon durumları
│   ├── ridge.json              Qwen çıkışlı harita çifti
│   └── reverse-ridge.json      Gemma çıkışlı harita çifti
├── src/                        Rust motoru ve C bağlantısı
├── benchmarks/                 Sorular, analiz ve tekrar betikleri
├── research/                   Yöntemler ve kalibrasyon
├── reports/                    Sürüm kontrolündeki deney kanıtları
└── rapor.md                    Son karşılaştırma
```

### 1. Temiz klonda arka ucu derleyin

Depo kökünde çalışın. Hazır bir `.local/llama` varsa tekrar klonlamadan önce `git -C .local/llama rev-parse HEAD` ile sürümü karşılaştırın. Özgün model klasörlerinde config, tokenizer dosyaları ve safetensors bulunmalıdır. Ara kopyalar için yaklaşık 15 GiB ek boş alan planlayın.

```bash
mkdir -p .local
git clone https://github.com/ggml-org/llama.cpp .local/llama
git -C .local/llama checkout 868803eb50d0c014f8c68a6ab94a877e90920416
cmake -S .local/llama -B .local/llama/build \
  -DGGML_METAL=ON -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF \
  -DCMAKE_BUILD_TYPE=Release
cmake --build .local/llama/build --target llama -j5
python3 -m venv .local/env
.local/env/bin/pip install torch==2.11.0 transformers==5.27.1 sentencepiece protobuf safetensors numpy
```

### 2. Modelleri inceleyip yerel kopyaları hazırlayın

```bash
cargo run --release --example plan
cargo run --release --example inspect -- gemma-2-2b-it qwen3.5-2b > .local/inventory.jsonl
sh examples/cc.sh examples/quant.c -o .local/quant
bash examples/prepare.sh
cargo build --release
```

[Plan örneği](examples/plan.rs) uyumlu çifti tanır. Çıktıda `dense residual layers 10 and 16` beklenir. Yeni bir mimari için otomatik bağlayıcı üretmez. [Hazırlama betiği](examples/prepare.sh) çevrimdışı dönüşüm yapar, Qwen için MTP’yi kapatır ve tamamlanmış dosyayı son adına taşır. Mevcut GGUF dosyasını atlar. Yarım kalmış eski bir dosya varsa boyutunu ve günlükleri doğrulayın. Tek başına dosyanın varlığı geçerli olduğu anlamına gelmez.

### 3. `sem-fusion` (ana sürüm) ve `specialist` (referans) kalibrasyonlarını üretin

Tek model ve sıralı token modları için bu aşama gerekmez. Ana sürüm `sem-fusion` (ve `medusa-v2` / `sem-pull`) için 620 benchmark-dışı ankor üzerinden çok-katmanlı kalibrasyon ve semantik yönlendirici üretilir:

```bash
unset MEDUSA_PANEL MEDUSA_PROBE MEDUSA_FRESH MEDUSA_BLIND
target/release/medusa collect-layers > .local/collect_layers.out
.local/env/bin/python -u research/analyze_layers.py --export > .local/analyze_layers.txt
target/release/medusa sem-fusion "Bir örnekle özyinelemeyi açıkla."
```

3. seri referansı `specialist` için 40 ankorluk eski haritalar ayrıca korunur:

```bash
unset MEDUSA_PANEL MEDUSA_PROBE MEDUSA_FRESH MEDUSA_BLIND
target/release/medusa collect > .local/hidden.jsonl
target/release/medusa collect-reverse > .local/reverse-hidden.jsonl
wc -l .local/hidden.jsonl .local/reverse-hidden.jsonl
.local/env/bin/python research/calibrate.py > .local/calibration.md
.local/env/bin/python research/calibrate.py --reverse > .local/reverse-calibration.md
target/release/medusa specialist "Bir örnekle özyinelemeyi açıkla."
```

Model, tokenizer, şablon, nicemleme veya katman konumu değiştiğinde eski haritaları ve `semantic-router.json` dosyasını geçerli varsaymayın; yeni model çifti için kalibrasyon yeniden çalıştırılmalıdır.

### 4. Tek `model.safetensors` + tek `tokenizer.json` paketleme (HuggingFace)

`sem-fusion` için donuk Gemma 2 2B IT + Qwen 3.5 2B (metin) ağırlıklarını ve `l_out-14` semantik yönlendiriciyi tek bir `model.safetensors` (~8,37 GiB BF16, 610 tensor) ve tek bir birleşik `tokenizer.json` (~20,5 MB) dosyasında paketleyebilirsiniz. Paketleyici 16 MiB bloklarla akış halinde yazar (8 GiB bellekli makinelerde ~340 MB tepe RSS), kaynak model klasörlerine dokunmaz ve ağırlıkları değiştirmez:

```bash
target/release/medusa pack-safetensors .local/medusa-5b
# veya doğrudan Python ile (özel model adı / HF repo kimliğiyle):
.local/env/bin/python research/pack_safetensors.py --out .local/medusa-5b --model-name "Medusa 5B"
```

Üretilen dizin (`model.safetensors`, `tokenizer.json`, `tokenizer_config.json`, `config.json`, `*_medusa.py`, `README.md`, `NOTICE` ve lisans dosyaları) standart `transformers` arayüzüyle (`trust_remote_code=True`, ~10+ GiB RAM/VRAM önerilir) yüklenir:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

path = ".local/medusa-5b"
tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    path, trust_remote_code=True, dtype=torch.bfloat16, device_map="auto"
)
print(model.generate_text("Rust dilinde üç elemanlı bir dizi örneği ver.", tok))
```

## Deneyleri yeniden çalıştırma

### Önce hızlı doğrulama

```bash
cargo fmt --check
cargo test --release
cargo build --release
.local/env/bin/python tests/calibration.py
.local/env/bin/python tests/round_four_calibration.py
.local/env/bin/python tests/pack_safetensors.py
target/release/medusa align > .local/alignment.jsonl
target/release/medusa verify > .local/intervention.jsonl
```

İlk altı komut biçim, Rust testleri, derleme, sayısal kalibrasyon ve tek-safetensors/tek-tokenizer paketleyici kontrollerini çalıştırır. Son ikisi gerçek modelleri yükler. `align` bayt sınırlarını karşılaştırır. `verify`, `.local/cca.json` ile iki aktarım yönünü bağımsız olarak açıp kapatır.

### Tek bir profili ölçme

```bash
unset MEDUSA_PANEL MEDUSA_PROBE MEDUSA_FRESH MEDUSA_BLIND
run=$(mktemp -d .local/manual.XXXXXX)
target/release/medusa sem-fusion > "$run/sem-fusion.jsonl" 2> "$run/sem-fusion.log"
MEDUSA_BLIND=1 target/release/medusa sem-fusion > "$run/blind-sem-fusion.jsonl" 2> "$run/blind.log"
MEDUSA_FRESH=1 target/release/medusa specialist-control > "$run/control.jsonl" 2> "$run/control.log"
wc -l "$run/sem-fusion.jsonl" "$run/blind-sem-fusion.jsonl" "$run/control.jsonl"
```

| Seçim | Kapsam |
|---|---|
| Ortam değişkeni yok | [60 geliştirme sorusu](benchmarks/tasks.tsv), 10 alan × 6 |
| `MEDUSA_FRESH=1` | [27 kısa soru](benchmarks/fresh.tsv), 9 alan × 3, uzun bağlam yok |
| `MEDUSA_BLIND=1` | [60 kör soru](benchmarks/blind.tsv), 10 alan × 6, 15 adversarial yönlendirici tuzağı dahil |
| `MEDUSA_PANEL=1` | Varsayılan kümede her alanın ilk sorusu, 10 satır |
| `MEDUSA_PROBE=1` | Varsayılan kümede önceki kayıplar, 6 ve 25 numaralı sorular |

Filtreleri tek tek kullanın. Sayılar sıfırdan başlar ve her kümede yeniden başlar. CLI profil adı dışında bir soru alırsa yalnız o soruyu yanıtlar. Giriş üst sınırı sohbet şablonu dahil 3800 token, bağlam 4096, tek soru için üretim 240, ölçüm için 20 token’dır.

### Tüm serileri tekrarlama

```bash
unset MEDUSA_PANEL MEDUSA_PROBE MEDUSA_FRESH MEDUSA_BLIND
bash benchmarks/round_four.sh
```

| Betik | Çalıştırdığı işler | Yeni çıktı klasörü |
|---|---|---|
| [round_four.sh](benchmarks/round_four.sh) | Eksikse 620 ankorluk kalibrasyon + yönlendiriciyi üretir, `BLIND-60` üzerinde `sem-fusion`, `medusa-v2`, `sem-pull`, `specialist`, `specialist-fast` ve `zero`/`mismatch` kontrollerini çalıştırır. | `.local/round4-run.*` |
| [light_trials.sh](benchmarks/light_trials.sh) | Önceki 60 soruluk Gemma, Qwen ve Light kayıtlarını kopyalar. Adaptive ile Specialist’i yeniden çalıştırır. 27 soruda beş profil ve Specialist kontrolünü çalıştırır. | `.local/light-run.*` |
| [second.sh](benchmarks/second.sh) | Sıralı token, iki kısa dikkat deneyi, Consensus, iki kayıp kontrolü ve Light. Hazır ters yön kalibrasyonu gerekir. | `.local/second.*` |
| [repeat.sh](benchmarks/repeat.sh) | İlk temel koşular, iki kalibrasyon, ridge, CCA, müdahale testi ve ters yön. Kendi çalışma klasöründe kalibrasyon üretir. | `.local/run.*` |

Betikler tek seferlik ve sıralıdır. Düşük bellekli makinelerde aynı anda birden fazla tam koşu başlatmayın. Tam ölçümler birkaç dakika sürebilir. Ham kayıtları yeniden üretmek için komutların çıktısını doğrudan `reports/` altına yönlendirmek arşivlenmiş verileri değiştirir. Yeni bir deneyi önce ayrı klasörde tamamlayın.

### Puanlama ve kayıtlar

- Her soru eşit ağırlıklıdır. Açgözlü token seçimi kullanılır. Qwen düşünme modu kapalıdır. Kod üretimi, hata ayıklama ve algoritma sorularında sınırlı bir tamsayı ifade yorumlayıcısı 416 pozitif girdi çifti dener. Modelin ürettiği sistem komutları çalıştırılmaz.
- Diğer görevler kısa referanslarla karşılaştırılır. `Farad (F)` gibi doğru bilgi içeren cevaplar biçim yüzünden puan kaybedebilir. Uzun bağlam testi 140 kayıttan değer bulmayı ölçer. Çok aşamalı alanda son profiller de iki kümede sıfır aldı.
- Her satırda `question`, `gold`, `answer`, `correct`, `error`, `truncated`, `tokens`, `ttft`, `seconds`, `tps` ve `peak_rss` bulunur. Yeni kayıtlarda `receiver` çıktı modelini, `relative_delta` iki yöndeki güncelleme normlarının oranını, 4. seride ayrıca `mode`, `routing_prob`, `fusion_beta` ve `changes` alanlarını gösterir.
- İlk token süresi şablon ve tokenizasyonu kapsar. Model yüklemesi hariçtir. Adım hızı ilk token sonrasında, varsa bitiş kararı dahil hesaplanır. Toplam hız için adım sayılarını ve süreleri ayrı ayrı toplayın. RSS süreç tepe değeridir. Her koşu tek kez ölçüldü.
- 60 kör soru ([blind.tsv](benchmarks/blind.tsv)) `00884c8` sürümünde ölçümden önce dondurulup 4. seri mimarisi (`766ce98`) sonrasında tek seferde ölçüldü.

## Kaynak kodda nereden başlanır?

| Dosya | Sorumluluk |
|---|---|
| [main.rs](src/main.rs) | CLI, sohbet şablonları, profil seçimi, test satırları, çıktı ve süre ölçümü |
| [round_four.rs](src/round_four.rs) | Ana sürüm `sem-fusion` ile `medusa-v2`, `sem-pull`, `dual-*` ve `zero`/`mismatch` kontrol akışı |
| [semantic_router.rs](src/semantic_router.rs) | Benchmark-dışı `l_out-14` gizli-durum yönlendirici ve entropi kalibrasyon istatistikleri |
| [prefix_fusion.rs](src/prefix_fusion.rs) | Z-skorlu entropi ağırlıklı tam UTF-8 çapraz-tokenizer önek olasılık füzyonu |
| [bridge_v2.rs](src/bridge_v2.rs) | Yüksek-ranklı çok-katmanlı norm-koruyucu `residual-pull` ve jeodezik `mismatch` kontrolü |
| [lib.rs](src/lib.rs) | Model kaydı, tensor denetimi, profil uyumu ve güvenli ifade puanlayıcısı |
| [native.c](src/native.c) · [build.rs](build.rs) | llama.cpp bağlantısı, CPU bağlamı, çok-katmanlı ggml geri çağrıları, donör erken çıkış, `top_probs` ve geri alma |
| [model_adapter.rs](src/model_adapter.rs) | Ortak adaptör, çok-katmanlı aktivasyon okuma/enjeksiyon ve `collect-layers` |
| [router.rs](src/router.rs) | 3. seri Specialist anahtar-kelime kuralı ve model/harita çiftinin değiştirilmesi |
| [fusion_scheduler.rs](src/fusion_scheduler.rs) · [hidden_state_bridge.rs](src/hidden_state_bridge.rs) | 3. seri ön geçiş sırası, bit-özdeş `prefill_fast` erken çıkış, düşük boyutlu dönüşüm |
| [adaptive.rs](src/adaptive.rs) | İlk iki logit farkına göre geçiş, paralel bileşeni çıkarma, son konumu tekrar işleme |
| [memory_bridge.rs](src/memory_bridge.rs) · [consensus.rs](src/consensus.rs) | Eşlenmiş örnekler üzerinden dikkat ve 2. seri ilk-bayt yeniden sıralama |
| [alternate.rs](src/alternate.rs) · [token_alignment.rs](src/token_alignment.rs) | Bağımsız önbellekler, token sırası, bayt ve karakter sınırı kontrolleri |
| [intervention.rs](src/intervention.rs) | Gidiş ve dönüş bağlantılarını ayrı ayrı kapatma deneyi |
| [analyze_layers.py](research/analyze_layers.py) · [round_four_compare.py](benchmarks/round_four_compare.py) | Katman hizalama matrisi, yönlendirici/köprü ihracı ve 4. seri karşılaştırma/hata ayrımı |
| [pack_safetensors.py](research/pack_safetensors.py) · [hf_package/](research/hf_package/) | `sem-fusion` için tek `model.safetensors` + tek `tokenizer.json` HuggingFace paketleyicisi |
| [light_compare.py](benchmarks/light_compare.py) | 3. seri satır eşleme, sistem metrikleri, köprüsüz referans |
| [tests](tests) | Puanlama, profil tanıma, kör küme izolasyonu ve sayısal kalibrasyon kontrolleri |

## Sık karşılaşılan sorunlar

| Belirti | Kontrol |
|---|---|
| Bağlayıcı `llama` veya `ggml` bulamıyor | Önce `.local/llama/build/bin` altındaki kütüphaneleri ve sabitlenmiş sürümü doğrulayın. Cargo tek başına llama.cpp derlemez. |
| `invalid magic` veya model yükleme hatası | GGUF yazımı ve nicemleme günlüklerini inceleyin. Hazırlama betiği mevcut hedefi yeniden üretmez. |
| `missing residual node` veya boyut hatası | `l_out-10` ve `l_out-16` adlarını, F32 satır düzenini, genişlikleri ve llama.cpp sürümünü kontrol edin. Körlemesine boyut dönüştürmeyin. |
| `specialist` başlarken harita dosyası eksik | Hem `ridge.json` hem `reverse-ridge.json` gerekir. Komutları depo kökünde çalıştırın. |
| Beklenenden az test satırı | Ortam filtrelerini temizleyin. TSV ve kalibrasyon metinleri `include_str!` ile gömüldüğü için değişiklikten sonra yeniden derleyin. |
| Uzun soruda beklenmeyen yanıt | CLI'ın 3800 token sınırını, yardımcı modelin 192 baytlık kuyruğunu, çıktıdaki `truncated` alanını ve seçilen profili kontrol edin. |

## Sonraki ajan için devir notları

**Başlangıç sürümü** [3413268](https://github.com/Uunan/Medusa/commit/3413268) Specialist, kontrol ve son ölçümleri birlikte içerir. İlk deneyin adı olan `medusa` geriye dönük tekrar için korunuyor. Yeni araştırmada kıyas noktaları `specialist`, `specialist-control`, `light`, `gemma` ve `qwen` olmalı.

### Öncelikli araştırma sorusu

**Çıktı modelini sabit tuttuğumuzda, doğru soruya ait yardımcı durum gerçekten daha fazla doğru cevap sağlıyor mu?** Yeni çalışmada şu sırayı öneriyoruz.

1. Önceden görülmemiş bir soru kümesi ve puanlama kuralı hazırlayın. Aynı problemi farklı biçimlerde sorun. Yönlendiriciyi sınamak için açık dil adları içermeyen teknik soruları ve teknik kelime geçen günlük soruları da ekleyin.
2. Her soru için alıcıyı sabitleyin. Aynı alıcıda sıfır aktarım, doğru eşlenmiş aktarım ve başka bir istemden alınmış, normu eşlenmiş yardımcı durum karşılaştırması yapın. Son seçenek henüz uygulanmadı.
3. Katman, kazanç, kalibrasyon kümesi ve yönlendirme değişkenlerinden her seferinde birini değiştirin. Aktarımın kazandırdığı ve kaybettirdiği soru numaralarını saklayın. Tek bir ortalama puan bu farkı gizler.
4. Özellikle iki modelin de kaçırdığı görevleri inceleyin. Kısa yanıt biçimi yüzünden kaybedilenleri muhakeme hatalarından ayrı raporlayın. Kod üretiminde daha geniş testlere geçerken üretilen kodu doğrudan ana makinede çalıştırmayın.
5. Performans için yardımcı modelin 16. bloktan sonraki hesaplarını atlamayı ayrı bir deneyde ölçün. Bu optimizasyon henüz yok. Önce ara durumların ve çıktıların korunduğunu doğrulayın.

### Değişiklik teslimi

- Ana motoru Rust’ta tutun. Python’u yerel dönüşüm, kalibrasyon ve analiz için kullanın. Yeni model ağırlığı indirmeyin ve mevcut kaynak model dosyalarını değiştirmeyin.
- Model ağırlıkları, yerel haritalar, araç günlükleri ve kimlik bilgilerini Git’e eklemeyin. `git status` ve `git diff --cached --stat` ile yalnızca amaçlanan dosyaların seçildiğini denetleyin.
- Derleme ve testlerden sonra başarısız koşuları da kaydedin. Her anlamlı değişikliği ayrı commit ile izlenebilir tutun. Yeni sonuçları ölçüm koşullarıyla birlikte [rapor.md](rapor.md) ve bu belgenin başındaki özette güncelleyin.
- Eski verileri koruyun. Yeni bir yöntem daha iyi puan alırsa tek modellerle, yönlendirme referansıyla ve aynı akışta sıfır aktarımla karşılaştırmadan kazancı köprüye atfetmeyin.

[Katkı rehberi](CONTRIBUTING.md) · [MIT lisansı](LICENSE) · [Deney kayıtları](reports/)

MIT lisansı Medusa koduna aittir. Gemma, Qwen ve üçüncü taraf yazılımların kendi lisansları geçerlidir.
