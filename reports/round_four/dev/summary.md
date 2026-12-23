### .local/r4_tmp_dev (N=60)

|Profil|Doğru|Başarı|İlk token (sn)|Yanıt (sn)|Adım/sn|RSS (MiB)|Medyan Δ (fwd/rev)|Değiş|Biçim/Muhakeme Hata|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|gemma|32/60|%53.33|2.798|3.295|14.55|3633|0.0000/0.0000|0|2/26|
|qwen|27/60|%45.00|2.104|2.286|19.95|2658|0.0000/0.0000|0|3/30|
|light|31/60|%51.67|3.979|4.546|12.97|4632|0.0274/0.0190|0|3/26|
|specialist|34/60|%56.67|3.630|3.953|15.22|4343|0.0062/0.0048|0|4/22|
|sem-pull-control|34/60|%56.67|3.883|4.206|14.20|4154|0.0000/0.0000|0|3/23|
|sem-pull|32/60|%53.33|2.495|2.666|28.30|4149|0.0282/0.0383|0|3/25|
|sem-pull-mismatch|32/60|%53.33|4.735|5.071|14.32|4589|0.0282/0.1084|0|3/25|
|sem-fusion|35/60|%58.33|3.478|4.026|10.10|4049|0.0000/0.0000|15|2/23|
|medusa-v2|34/60|%56.67|2.483|2.790|17.82|4069|0.0135/0.0181|19|2/24|
|medusa-v2-mismatch|31/60|%51.67|3.012|3.265|18.30|4353|0.0135/0.0181|13|2/27|
|dual-qwen-a0|30/60|%50.00|1.864|2.157|15.28|4127|0.0000/0.0000|18|1/29|

|Alan|gemma|qwen|light|specialist|sem-pull-control|sem-pull|sem-pull-mismatch|sem-fusion|medusa-v2|medusa-v2-mismatch|dual-qwen-a0|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Genel bilgi (/6)|4|3|4|4|4|4|4|4|4|4|4|
|Mantık (/6)|4|3|4|4|4|4|4|4|4|4|3|
|Matematik (/6)|1|2|1|2|2|2|2|2|2|2|2|
|Türkçe (/6)|5|3|5|5|5|5|5|5|5|5|3|
|İngilizce (/6)|5|4|4|5|5|4|4|5|4|4|5|
|Kodlama (/6)|4|4|4|4|4|3|3|5|5|4|5|
|Hata ayıklama (/6)|2|3|2|3|3|3|3|3|3|2|3|
|Algoritma (/6)|1|1|1|1|1|1|1|1|1|0|1|
|Uzun bağlam (/6)|6|4|6|6|6|6|6|6|6|6|4|
|Çok aşamalı (/6)|0|0|0|0|0|0|0|0|0|0|0|

Tek model ayrışımı: ortak doğru=21, yalnız Gemma=11 [1, 3, 6, 19, 23, 29, 35, 39, 45, 49, 52], yalnız Qwen=6 [5, 17, 33, 37, 38, 44], ortak yanlış=22, birlik üst sınırı=38/60.

#### Eşleştirilmiş Kontroller ve Kazanım/Kayıp Soru Numaraları
- **light**: alıcı={'gemma': 60} | köprüsüz-ref=32/60 (+[] / -[25])
- **specialist**: alıcı={'gemma': 36, 'qwen': 24} | köprüsüz-ref=34/60 (+[] / -[])
- **sem-pull**: alıcı={'gemma': 36, 'qwen': 24} | köprüsüz-ref=34/60 (+[] / -[25, 31]) | vs zero-control (34/60): +[] / -[25, 31] | vs mismatch-control (32/60): +[] / -[]
- **sem-fusion**: alıcı={'gemma': 36, 'qwen': 24} | köprüsüz-ref=34/60 (+[35] / -[])
- **medusa-v2**: alıcı={'gemma': 36, 'qwen': 24} | köprüsüz-ref=34/60 (+[35] / -[25]) | vs mismatch-control (31/60): +[35, 41, 44] / -[]
- **dual-qwen-a0**: alıcı={'qwen': 60} | köprüsüz-ref=27/60 (+[1, 29, 35] / -[])
