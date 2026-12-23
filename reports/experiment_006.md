# 006 · Ters yön
İlk 32 örnek uyum, son 8 doğrulama için ayrıldı. Ortalama merkezlenmiş kosinüs ve sıfır değişim kestirimine göre kare hata oranı raporlandı. Daha düşük hata daha iyi. Üretim köprüleri sonrasında 40 örneğin tamamıyla kuruldu.

|Yöntem|Yön|Kosinüs|Hata oranı|
|---|---|---:|---:|
|ridge|G → Q|0.7615|0.4051|
|ridge|Q → G|0.5797|0.6519|
|orthogonal|G → Q|0.7046|0.4919|
|orthogonal|Q → G|0.5552|0.6989|
|cca|G → Q|0.7149|0.4641|
|cca|Q → G|0.5088|0.7372|
## reverse

gemma ile harfiyen farklı 18 yanıt [6, 13, 14, 15, 16, 18, 25, 30, 33, 34, 36, 37, 38, 40, 41, 44, 57, 58].

G → Q göreli ekleme normu, medyan 0.2051, en yüksek 0.2234.

Q → G göreli ekleme normu, medyan 0.2318, en yüksek 0.2760.

Uzun istemlerde ilk token ortalaması 24.584 sn.

Kısa istemlerde ilk token ortalaması 1.345 sn.

