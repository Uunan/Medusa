### .local/r4_tmp_fresh (N=27)

|Profil|Doğru|Başarı|İlk token (sn)|Yanıt (sn)|Adım/sn|RSS (MiB)|Medyan Δ (fwd/rev)|Değiş|Biçim/Muhakeme Hata|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|gemma|14/27|%51.85|0.653|1.119|15.02|3731|0.0000/0.0000|0|0/13|
|qwen|14/27|%51.85|0.565|0.704|21.31|2603|0.0000/0.0000|0|0/13|
|light|14/27|%51.85|1.473|1.964|13.67|4305|0.0278/0.0190|0|0/13|
|specialist|16/27|%59.26|1.296|1.528|17.41|4453|0.0067/0.0048|0|0/11|
|specialist-control|15/27|%55.56|1.375|1.599|17.35|4512|0.0000/0.0000|0|0/12|
|specialist-fast|16/27|%59.26|1.199|1.463|15.31|4572|0.0067/0.0048|0|0/11|
|pull-qwen-control|14/27|%51.85|1.160|1.321|18.35|3267|0.0000/0.0000|0|0/13|
|pull-qwen|15/27|%55.56|1.332|1.510|17.29|4200|0.0225/0.1134|0|0/12|
|pull-qwen-mismatch|13/27|%48.15|2.074|2.268|18.55|4265|0.0225/0.1134|0|0/14|
|pull-gemma-control|14/27|%51.85|1.363|1.892|13.24|4525|0.0000/0.0000|0|0/13|
|pull-gemma|15/27|%55.56|1.502|2.018|13.14|4046|0.0682/0.2387|0|0/12|
|pull-gemma-mismatch|14/27|%51.85|2.087|2.587|13.78|4200|0.0682/0.2387|0|0/13|
|dual-qwen-a0|17/27|%62.96|1.470|1.901|8.84|4442|0.0000/0.0000|16|0/10|
|dual-qwen-mismatch|11/27|%40.74|2.187|2.508|9.11|4451|0.0225/0.1134|10|0/16|
|dual-gemma|15/27|%55.56|1.414|2.228|8.28|4370|0.0378/0.1258|3|0/12|
|dual-gemma-mismatch|13/27|%48.15|2.072|2.932|8.22|4480|0.0378/0.1258|5|0/14|
|sem-pull-control|15/27|%55.56|2.193|2.434|16.13|4469|0.0000/0.0000|0|0/12|
|sem-pull|16/27|%59.26|0.929|1.073|27.65|4025|0.0316/0.0490|0|0/11|
|sem-pull-mismatch|14/27|%51.85|2.792|3.078|16.69|4536|0.0380/0.1535|0|0/13|
|sem-fusion|17/27|%62.96|1.848|2.441|8.17|4032|0.0000/0.0000|11|0/10|
|sem-fusion-mismatch|13/27|%48.15|2.692|3.123|8.76|4279|0.0000/0.0000|9|0/14|
|medusa-v2|17/27|%62.96|0.987|1.243|18.83|4432|0.0151/0.0232|9|0/10|
|medusa-v2-mismatch|13/27|%48.15|1.594|1.891|14.57|4464|0.0151/0.0232|7|0/14|

|Alan|gemma|qwen|light|specialist|specialist-control|specialist-fast|pull-qwen-control|pull-qwen|pull-qwen-mismatch|pull-gemma-control|pull-gemma|pull-gemma-mismatch|dual-qwen-a0|dual-qwen-mismatch|dual-gemma|dual-gemma-mismatch|sem-pull-control|sem-pull|sem-pull-mismatch|sem-fusion|sem-fusion-mismatch|medusa-v2|medusa-v2-mismatch|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Genel bilgi (/3)|3|3|3|3|3|3|3|3|3|3|3|3|3|2|3|3|3|3|3|3|3|3|3|
|Mantık (/3)|2|2|2|2|2|2|2|2|2|2|2|2|2|2|2|2|2|2|2|2|2|2|2|
|Matematik (/3)|1|1|1|1|1|1|1|2|1|1|2|2|2|1|2|1|1|2|1|2|1|2|1|
|Türkçe (/3)|2|2|2|2|2|2|2|2|2|2|2|2|2|2|2|2|2|2|2|2|2|2|2|
|İngilizce (/3)|3|2|3|3|3|3|2|2|2|3|3|3|3|2|3|3|3|3|3|3|3|3|3|
|Kodlama (/3)|1|2|1|2|2|2|2|2|2|1|1|1|2|2|1|1|2|2|2|2|2|2|1|
|Hata ayıklama (/3)|1|2|1|3|2|3|2|2|1|1|1|0|2|0|1|0|2|2|1|2|0|2|1|
|Algoritma (/3)|1|0|1|0|0|0|0|0|0|1|1|1|1|0|1|1|0|0|0|1|0|1|0|
|Çok aşamalı (/3)|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|

Tek model ayrışımı: ortak doğru=10, yalnız Gemma=4 [12, 15, 20, 22], yalnız Qwen=4 [16, 17, 18, 19], ortak yanlış=9, birlik üst sınırı=18/27.

#### Eşleştirilmiş Kontroller ve Kazanım/Kayıp Soru Numaraları
- **light**: alıcı={'gemma': 27} | köprüsüz-ref=14/27 (+[] / -[])
- **specialist**: alıcı={'gemma': 15, 'qwen': 12} | köprüsüz-ref=15/27 (+[20] / -[]) | vs zero-control (15/27): +[20] / -[]
- **specialist-fast**: alıcı={'gemma': 15, 'qwen': 12} | köprüsüz-ref=15/27 (+[20] / -[])
- **pull-qwen**: alıcı={'qwen': 27} | köprüsüz-ref=14/27 (+[7] / -[]) | İKİ MODELİN KAÇIRDIĞI YENİ DOĞRULAR=[7] | vs zero-control (14/27): +[7] / -[] | vs mismatch-control (13/27): +[7, 19] / -[]
- **pull-gemma**: alıcı={'gemma': 27} | köprüsüz-ref=14/27 (+[7] / -[]) | İKİ MODELİN KAÇIRDIĞI YENİ DOĞRULAR=[7] | vs zero-control (14/27): +[7] / -[] | vs mismatch-control (14/27): +[20] / -[]
- **dual-qwen-a0**: alıcı={'qwen': 27} | köprüsüz-ref=14/27 (+[7, 12, 22] / -[]) | İKİ MODELİN KAÇIRDIĞI YENİ DOĞRULAR=[7]
- **dual-gemma**: alıcı={'gemma': 27} | köprüsüz-ref=14/27 (+[7] / -[]) | İKİ MODELİN KAÇIRDIĞI YENİ DOĞRULAR=[7] | vs mismatch-control (13/27): +[7, 20] / -[]
- **sem-pull**: alıcı={'gemma': 15, 'qwen': 12} | köprüsüz-ref=15/27 (+[7] / -[]) | İKİ MODELİN KAÇIRDIĞI YENİ DOĞRULAR=[7] | vs zero-control (15/27): +[7] / -[] | vs mismatch-control (14/27): +[7, 19] / -[]
- **sem-fusion**: alıcı={'gemma': 15, 'qwen': 12} | köprüsüz-ref=15/27 (+[7, 22] / -[]) | İKİ MODELİN KAÇIRDIĞI YENİ DOĞRULAR=[7] | vs mismatch-control (13/27): +[7, 18, 19, 22] / -[]
- **medusa-v2**: alıcı={'gemma': 15, 'qwen': 12} | köprüsüz-ref=15/27 (+[7, 22] / -[]) | İKİ MODELİN KAÇIRDIĞI YENİ DOĞRULAR=[7] | vs mismatch-control (13/27): +[7, 16, 18, 19, 22] / -[20]
