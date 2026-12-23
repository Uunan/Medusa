### reports/round_four/blind (N=60)

|Profil|Doğru|Başarı|İlk token (sn)|Yanıt (sn)|Adım/sn|RSS (MiB)|Medyan Δ (fwd/rev)|Değiş|Biçim/Muhakeme Hata|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|gemma|30/60|%50.00|1.799|2.075|25.89|3065|0.0000/0.0000|0|1/29|
|qwen|29/60|%48.33|1.407|1.512|33.24|2665|0.0000/0.0000|0|2/29|
|specialist|31/60|%51.67|2.681|2.904|24.42|4299|0.0064/0.0048|0|0/29|
|specialist-control|31/60|%51.67|2.510|2.715|26.83|4012|0.0000/0.0000|0|0/29|
|specialist-fast|31/60|%51.67|2.346|2.549|26.85|4431|0.0064/0.0048|0|0/29|
|sem-pull-control|30/60|%50.00|2.547|2.722|27.33|4384|0.0000/0.0000|0|2/28|
|sem-pull|30/60|%50.00|4.019|4.334|15.02|3640|0.0290/0.0152|0|2/28|
|sem-pull-mismatch|30/60|%50.00|5.000|5.304|15.29|4245|0.0290/0.0152|0|2/28|
|sem-fusion|32/60|%53.33|4.025|4.620|8.55|4408|0.0000/0.0000|20|2/26|
|sem-fusion-mismatch|31/60|%51.67|4.797|5.339|9.14|4534|0.0000/0.0000|16|2/27|
|medusa-v2|31/60|%51.67|4.225|4.838|8.62|4022|0.0139/0.0072|26|2/27|
|medusa-v2-mismatch|31/60|%51.67|4.697|5.192|9.43|4293|0.0139/0.0072|18|2/27|
|dual-qwen-a0|30/60|%50.00|3.021|3.454|8.85|4137|0.0000/0.0000|23|3/27|
|dual-qwen-a0-mismatch|29/60|%48.33|3.687|4.055|9.97|4389|0.0000/0.0000|17|2/29|

|Alan|gemma|qwen|specialist|specialist-control|specialist-fast|sem-pull-control|sem-pull|sem-pull-mismatch|sem-fusion|sem-fusion-mismatch|medusa-v2|medusa-v2-mismatch|dual-qwen-a0|dual-qwen-a0-mismatch|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Genel bilgi (/6)|5|4|5|5|5|5|5|5|5|5|5|5|4|4|
|Mantık (/6)|4|3|4|4|4|4|4|4|4|4|4|4|3|3|
|Matematik (/6)|1|3|2|2|2|2|2|2|2|2|2|2|2|3|
|Türkçe (/6)|3|4|3|3|3|3|3|3|3|3|3|3|4|3|
|İngilizce (/6)|6|5|6|6|6|6|6|6|6|6|6|6|5|5|
|Kodlama (/6)|2|1|1|1|1|1|1|1|3|3|3|3|3|3|
|Hata ayıklama (/6)|3|3|3|3|3|3|3|3|3|2|2|2|3|2|
|Algoritma (/6)|1|1|2|2|2|1|1|1|1|1|1|1|1|1|
|Uzun bağlam (/6)|5|5|5|5|5|5|5|5|5|5|5|5|5|5|
|Çok aşamalı (/6)|0|0|0|0|0|0|0|0|0|0|0|0|0|0|

Tek model ayrışımı: ortak doğru=21, yalnız Gemma=9 [4, 11, 22, 25, 32, 35, 36, 45, 53], yalnız Qwen=8 [14, 17, 18, 23, 31, 37, 44, 51], ortak yanlış=22, birlik üst sınırı=38/60.

#### Eşleştirilmiş Kontroller ve Kazanım/Kayıp Soru Numaraları
- **specialist**: alıcı={'gemma': 42, 'qwen': 18} | köprüsüz-ref=31/60 (+[] / -[]) | vs zero-control (31/60): +[] / -[]
- **specialist-fast**: alıcı={'gemma': 42, 'qwen': 18} | köprüsüz-ref=31/60 (+[] / -[])
- **sem-pull**: alıcı={'gemma': 37, 'qwen': 23} | köprüsüz-ref=30/60 (+[] / -[]) | vs zero-control (30/60): +[] / -[] | vs mismatch-control (30/60): +[] / -[]
- **sem-fusion**: alıcı={'gemma': 37, 'qwen': 23} | köprüsüz-ref=30/60 (+[32, 35] / -[]) | vs mismatch-control (31/60): +[37] / -[]
- **medusa-v2**: alıcı={'gemma': 37, 'qwen': 23} | köprüsüz-ref=30/60 (+[32, 35] / -[39]) | vs mismatch-control (31/60): +[37] / -[39]
- **dual-qwen-a0**: alıcı={'qwen': 60} | köprüsüz-ref=29/60 (+[32, 35] / -[14]) | vs mismatch-control (29/60): +[20, 37] / -[14]
