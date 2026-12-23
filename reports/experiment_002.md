# 002 · Temsil kalibrasyonu

İlk 32 örnek uyum, son 8 doğrulama için ayrıldı. Ortalama merkezlenmiş kosinüs ve sıfır değişim kestirimine göre kare hata oranı raporlandı. Daha düşük hata daha iyi. Üretim köprüleri sonrasında 40 örneğin tamamıyla kuruldu.

|Yöntem|Yön|Kosinüs|Hata oranı|
|---|---|---:|---:|
|ridge|Q → G|0.6207|0.6057|
|ridge|G → Q|0.6841|0.5358|
|orthogonal|Q → G|0.5458|0.7642|
|orthogonal|G → Q|0.6393|0.5865|
|cca|Q → G|0.5518|0.6953|
|cca|G → Q|0.6413|0.6008|
