# Medusa ölçümleri

Apple M1, 8 GiB, CPU, Q4_K_M. Her sistem ayrı süreçte çalıştı. Model yüklemesi hariç, ilk sorgu dahil. Süreler saniye. İlk token süresine şablon ve tokenizasyon dahil. Üretim hızı ilk token sonrası adımların toplam süreye bölümü, varsa durdurma adımı dahil. RSS süreç tepe değeridir, Metal bellek tahsisini ayrı ölçmez.

|Sistem|Doğru|Başarı|İlk token ort.|Token/sn|Yanıt ort.|RSS MiB|Çıkarım hatası|Sınıra ulaştı|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|gemma|32/60|53.3%|2.798|14.55|3.295|3633|0.0%|2|
|qwen|27/60|45.0%|2.104|19.95|2.286|2658|0.0%|1|

|Alan (6 soru)|gemma|qwen|
|---|---:|---:|
|knowledge|4|3|
|logic|4|3|
|math|1|2|
|tr|5|3|
|en|5|4|
|code|4|4|
|debug|2|3|
|algorithm|1|1|
|long|6|4|
|multi|0|0|

Her soru eşit ağırlıklı. Açgözlü seçim, 20 token sınırı, Qwen düşünme modu kapalı. Kod, hata ayıklama ve algoritma puanları 416 pozitif girdi çifti üzerinde tamsayı ifadesi eşdeğerliğini ölçer. Diğer yanıtlar kısa referanslarla karşılaştırılır. Uzun bağlam testi 140 kayıt içinde anahtar arar. Bu testler kapsamlı yazılım üretimini, serbest anlatımı veya tam bağlam sınırını ölçmez. Öznel puan verilmedi.

Gemma Türkçe ve uzun bağlamda ikişer, genel bilgi, mantık ve İngilizcede birer soru önde. Qwen matematik ve hata ayıklamada birer soru önde ve daha hızlı. Çok aşamalı sorularda ikisi de sıfır aldı. Altı soruluk kategorilerden genel yetenek sıralaması çıkarılamaz. Kısa yanıt şartı puanı etkiliyor. Örneğin Gemma'nın 5 numaralı “Farad (F)” ve Qwen'in 23 numaralı “Kısa yanıt: Hafif” yanıtı doğru bilgiyi içerse de tam eşleşmediği için puan almadı. Önceden tanımlanmış kurallar korunmuştur.
