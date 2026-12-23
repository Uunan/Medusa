### reports/round_four/blind (N=60)

|Profil|Doğru|Başarı|İlk token (sn)|Yanıt (sn)|Adım/sn|RSS (MiB)|Medyan Δ (fwd/rev)|Değiş|Biçim/Muhakeme Hata|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|gemma|30/60|%50.00|1.799|2.075|25.89|3065|0.0000/0.0000|0|1/29|
|qwen|29/60|%48.33|1.407|1.512|33.24|2665|0.0000/0.0000|0|2/29|
|specialist|31/60|%51.67|2.681|2.904|24.42|4299|0.0064/0.0048|0|0/29|
|specialist-control|31/60|%51.67|2.510|2.715|26.83|4012|0.0000/0.0000|0|0/29|
|specialist-fast|31/60|%51.67|2.346|2.549|26.85|4431|0.0064/0.0048|0|0/29|
|sem-pull-control|30/60|%50.00|2.547|2.722|27.33|4384|0.0000/0.0000|0|2/28|

|Alan|gemma|qwen|specialist|specialist-control|specialist-fast|sem-pull-control|
|---|---:|---:|---:|---:|---:|---:|
|Genel bilgi (/6)|5|4|5|5|5|5|
|Mantık (/6)|4|3|4|4|4|4|
|Matematik (/6)|1|3|2|2|2|2|
|Türkçe (/6)|3|4|3|3|3|3|
|İngilizce (/6)|6|5|6|6|6|6|
|Kodlama (/6)|2|1|1|1|1|1|
|Hata ayıklama (/6)|3|3|3|3|3|3|
|Algoritma (/6)|1|1|2|2|2|1|
|Uzun bağlam (/6)|5|5|5|5|5|5|
|Çok aşamalı (/6)|0|0|0|0|0|0|

Tek model ayrışımı: ortak doğru=21, yalnız Gemma=9 [4, 11, 22, 25, 32, 35, 36, 45, 53], yalnız Qwen=8 [14, 17, 18, 23, 31, 37, 44, 51], ortak yanlış=22, birlik üst sınırı=38/60.

#### Eşleştirilmiş Kontroller ve Kazanım/Kayıp Soru Numaraları
- **specialist**: alıcı={'gemma': 42, 'qwen': 18} | köprüsüz-ref=31/60 (+[] / -[]) | vs zero-control (31/60): +[] / -[]
- **specialist-fast**: alıcı={'gemma': 42, 'qwen': 18} | köprüsüz-ref=31/60 (+[] / -[])
