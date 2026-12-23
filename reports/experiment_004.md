# 004 · Her kategorinin ilk sorusu

Sıfır kazançlı kontrol de iki modeli ve bölünmüş Qwen ön geçişini çalıştırır. Eşleşme karşılaştırması ham yanıt üzerindedir. Bu küçük alt küme genel üstünlük ölçümü için yeterli değildir.

|Sistem|Doğru / 10|Qwen ile farklı yanıt ID|İlk token ort. sn|Adım/sn|RSS MiB|
|---|---:|---|---:|---:|---:|
|gemma|6|[0, 6, 12, 18, 24, 30, 36, 42, 48, 54]|2.746|14.64|3633|
|qwen|5|[]|2.058|22.33|2658|
|control_panel|5|[]|3.368|23.14|4233|
|medusa|2|[0, 6, 18, 24, 30, 36, 54]|3.028|21.69|4401|
|bounded-ridge_panel|5|[24]|3.210|24.70|4391|
|orthogonal_panel|4|[6, 24, 36]|3.632|22.89|4535|
|bounded-cca|5|[24]|3.248|20.70|4256|
