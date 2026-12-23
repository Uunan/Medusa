# Light sonrası deneyler

Bu deneylerde tek yanıt üretilir. Birinci ve ikinci yön için ayrı kalibrasyon haritaları vardır. Metin modelleri Gemma 2 2B IT ve Qwen 3.5 2B, nicemleme Q4_K_M ve arka uç llama.cpp CPU'dur. Özgün model dosyaları değişmez.

## Adaptive

Gemma kendi şablonunun son token'ından önce 10. blok durumunu saklar. Şablonun son token'ını müdahalesiz hesaplayıp ilk iki çıktı logiti arasındaki farkı ölçer. 192 baytı aşan sorularda, ilk seçim bitişse veya fark 1,5 ve üzerindeyse Gemma tek başına devam eder. Fark, doğru cevap olasılığının kalibre edilmiş tahmini değildir.

Diğer durumlarda gidiş için Light’ın 0,05 katsayısı kullanılır. Dönüş katsayısı 0,05 × (1 − fark / 1,5) olur. Gemma’nın mevcut 16. blok vektörüne paralel bileşen çıkarılır. Güncelleme normu anlık alıcı normunun en fazla %1,5’i olacak şekilde bu belirsizlik katsayısıyla küçültülür. Ardından yalnız son şablon konumu Gemma önbelleğinden kaldırılır ve güncelleme eklenerek yeniden hesaplanır. Henüz kullanıcıya token gönderilmemiştir.

## Specialist

İstemdeki teknik sözcükler, ok işareti veya en az iki rakamla birlikte belirli aritmetik işlemler Qwen çıkışını seçer. Diğer metinlerde yanıtı Gemma üretir. Tam liste [router.rs](../src/router.rs) dosyasındadır. Seçici değerlendirme kategorisine, soru numarasına veya cevap anahtarına erişmez. Teknik sözcüklerin varlığı hatalı seçimlere neden olabilir. Özellikle kod testlerinde ortak Rust talimatı yönlendirmeyi kolaylaştırır.

Seçim değiştiğinde iki modelin görevi ve iki yöndeki harita çifti birlikte değiştirilir. Seçilen model 10. bloktan diğerine aktarır, 16. blokta geri alır. İki yönde de katsayı 0,0125, kalibrasyon medyanına göre üst sınır %20’dir. Yardımcı model uzun istemlerde son 192 UTF-8 baytını ve önceki modelden gelen güncellemeyi görür. Sonraki token'lar yalnızca seçilen modelden gelir.

## Yeniden ölçüm

[Kurulum](setup.md) sonrasında iki GGUF ve iki yönde ridge kalibrasyonları gereklidir. Kalibrasyonlar yoksa ana dizinde aşağıdaki komutlar kullanılır.

```sh
target/release/medusa collect > .local/hidden.jsonl
.local/env/bin/python research/calibrate.py
target/release/medusa collect-reverse > .local/reverse-hidden.jsonl
.local/env/bin/python research/calibrate.py --reverse
```

`bash benchmarks/light_trials.sh` mevcut temel kayıtları yeni bir dizine kopyalar, iki yeni yöntemi eski görevlerde, beş sistemi yeni görevlerde birer kez çalıştırır. Eski kayıtların üzerine yazmaz. Çıktı tablosunda köprünün iki yönde de sıfırdan farklı güncelleme yaptığı soru sayısı gösterilir. Yalnız yönlendirme karşılaştırması, seçilen tek modelin daha önce ölçülen yanıtlarından hesaplanır. Buna ayrı bir süre atfedilmez.
