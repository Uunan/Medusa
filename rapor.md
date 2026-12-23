# Medusa — Light, Adaptive ve Specialist

23 Aralık 2026 · Üçüncü deney serisi

**İki test kümesinde de en yüksek doğruluğu Specialist elde etti.** Geliştirme testinde 34/60 (%56,67), yeni kısa sorularda 16/27 (%59,26) doğru yanıt verdi. Light’a göre sırasıyla 3 ve 2 ek doğru kazandı. Önceki raporun yerini alan bu belge önceki deney kayıtlarını değiştirmez.

| Karşılaştırma | 60 soru | 27 yeni soru |
|---|---:|---:|
| Specialist’in Light’a göre farkı | +5,00 yüzde puan | +7,41 yüzde puan |
| Specialist’in en iyi tek modele göre farkı | +3,33 yüzde puan | +7,41 yüzde puan |
| Aynı model seçimleriyle tek model kayıtlarından hesaplanan doğru sayısı | 34 | 15 |
| Her iki tek modelin de kaçırdığı, Specialist’in çözdüğü soru | 0 | 0 |

**Kazancın ana kaynağı model seçimi.** İlk 60 soruda tek tek model kayıtlarıyla aynı doğru ve yanlışlar görüldü. Yeni sorularda yalnızca 20 numaralı hata ayıklama görevinin puanı seçilen tek modele göre değişti. İstenen ifade x ile y toplamının üç katıydı. Qwen tek başına `3*x+y`, Gemma tek başına `(x+y)*3`, Qwen çıkışlı Specialist ise `3*(x+y)` üretti.

## 60 soruluk geliştirme testi

|Profil|Doğru|Başarı|İlk token (sn)|Yanıt (sn)|Adım/sn|RSS (MiB)|Köprü açık|
|---|---:|---:|---:|---:|---:|---:|---:|
|gemma|32/60|%53,33|2,798|3,295|14,55|3633|0|
|qwen|27/60|%45,00|2,104|2,286|19,95|2658|0|
|light|31/60|%51,67|3,979|4,546|12,97|4632|60|
|adaptive|31/60|%51,67|3,338|3,831|14,26|4117|29|
|specialist|34/60|%56,67|3,630|3,953|15,22|4343|60|

|Alan|gemma|qwen|light|adaptive|specialist|
|---|---:|---:|---:|---:|---:|
|Genel bilgi (/6)|4|3|4|4|4|
|Mantık (/6)|4|3|4|4|4|
|Matematik (/6)|1|2|1|1|2|
|Türkçe (/6)|5|3|5|5|5|
|İngilizce (/6)|5|4|4|4|5|
|Kodlama (/6)|4|4|4|4|4|
|Hata ayıklama (/6)|2|3|2|2|3|
|Algoritma (/6)|1|1|1|1|1|
|Uzun bağlam (/6)|6|4|6|6|6|
|Çok aşamalı (/6)|0|0|0|0|0|

Specialist, 36 soruda Gemma’yı, 24 soruda Qwen’i çıktı modeli olarak seçti. Aynı seçimlerle tek model kayıtlarından hesaplanan köprüsüz referans 34/60. Ham yanıtı değişen soru sayısı 3. Doğruluk sonucu değişen soru numaraları [].

- adaptive için Light’a göre kazanılanlar [], kaybedilenler []. İki tek modelin de kaçırdığı yeni doğrular [].
- specialist için Light’a göre kazanılanlar [17, 25, 33, 37, 38, 44], kaybedilenler [35, 39, 45]. İki tek modelin de kaçırdığı yeni doğrular [].

## 27 yeni kısa soru

|Profil|Doğru|Başarı|İlk token (sn)|Yanıt (sn)|Adım/sn|RSS (MiB)|Köprü açık|
|---|---:|---:|---:|---:|---:|---:|---:|
|gemma|14/27|%51,85|0,653|1,119|15,02|3731|0|
|qwen|14/27|%51,85|0,565|0,704|21,31|2603|0|
|light|14/27|%51,85|1,473|1,964|13,67|4305|27|
|adaptive|13/27|%48,15|1,161|1,647|13,87|4296|12|
|specialist|16/27|%59,26|1,296|1,528|17,41|4453|27|

|Alan|gemma|qwen|light|adaptive|specialist|
|---|---:|---:|---:|---:|---:|
|Genel bilgi (/3)|3|3|3|3|3|
|Mantık (/3)|2|2|2|2|2|
|Matematik (/3)|1|1|1|1|1|
|Türkçe (/3)|2|2|2|2|2|
|İngilizce (/3)|3|2|3|3|3|
|Kodlama (/3)|1|2|1|1|2|
|Hata ayıklama (/3)|1|2|1|0|3|
|Algoritma (/3)|1|0|1|1|0|
|Çok aşamalı (/3)|0|0|0|0|0|

Specialist, 15 soruda Gemma’yı, 12 soruda Qwen’i çıktı modeli olarak seçti. Aynı seçimlerle tek model kayıtlarından hesaplanan köprüsüz referans 15/27. Ham yanıtı değişen soru sayısı 2. Doğruluk sonucu değişen soru numaraları [20].

- adaptive için Light’a göre kazanılanlar [], kaybedilenler [20]. İki tek modelin de kaçırdığı yeni doğrular [].
- specialist için Light’a göre kazanılanlar [16, 17, 18, 19], kaybedilenler [15, 22]. İki tek modelin de kaçırdığı yeni doğrular [].

## Aynı hesap akışında sıfır aktarım

Model seçimi ve iki adımlı istem işleme korundu, iki gizli durum güncellemesi sıfırlandı. Kontrol 15/27 doğru verdi. Specialist ile doğruluğu farklı soru numaraları [20].

Kontrolde kaybolan bu tek doğru, köprünün bu örnekte katkı sağladığını destekliyor. Bu farkı başka görevlere genellemek için daha geniş ve bağımsız bir test gerekir. [Kontrol kayıtları](reports/fresh/specialist-control.csv)

## Yöntem ve yorum

- **Light** yanıtı Gemma ile üretir. Gemma → Qwen → Gemma yolunda iki yöndeki ridge katsayısı 0,05’tir.
- **Adaptive** Gemma’nın ilk iki adayının logit farkı 1,5’in altındaysa son şablon konumunu tekrar hesaplar. Qwen’in güncellemesinden alıcı durumuna paralel bileşeni çıkarır. Uzunluğu 192 baytı aşan istemlerde yalnız Gemma çalışır. Bu nedenle hız farkı hem seçici aktarımdan hem uzun girdilerde ikinci modeli atlamaktan etkilenir.
- **Specialist** teknik sözcükler veya aritmetik işaretlere göre çıktı modelini seçer. Kod ve bazı matematik istemlerinde Qwen, diğerlerinde Gemma son yanıtı üretir. İki yönde 0,0125 katsayılı ridge aktarımı kullanılır. Seçici soru numarasını veya cevap anahtarını okumaz. Kod sorularının ortak Rust talimatı, bu testte teknik istemleri ayırt etmeyi kolaylaştırır.
- **Köprüsüz referans** her soruda Specialist’in seçtiği modelin tek başına ölçülmüş yanıtıdır. Aynı seçim kuralı uygulandığında elde edilecek doğruluğu hesaplar. Ayrı bir zaman ölçümü yoktur. Bu karşılaştırma puan farkını yorumlamak içindir.

## Ölçüm sınırları

Apple M1, 8 GiB, dört CPU iş parçacığı, Q4_K_M ve açgözlü seçim kullanıldı. Qwen düşünme modu kapalıydı. Her yanıt 20 token ile sınırlıydı. Kod, hata ayıklama ve algoritma yanıtları 416 girdi çiftinde tamsayı ifadeleriyle sınandı. Diğer sorular kısa referans yanıtlarla karşılaştırıldı. Biçim farkları puanı etkileyebilir.

Süreler yükleme hariç, ilk sorgu dahil ortalamalardır. Adım hızı ilk token sonrasında durdurma kararı dahil hesaplandı. RSS süreç tepe belleğidir. Köprü açık sütunu iki yöndeki güncellemenin de sıfırdan farklı olduğu soru sayısını verir. Soru numaraları her kümede sıfırdan başlar.

İlk 60 soruda Gemma, Qwen ve Light önceki kayıtlardan alındı. Sonraki 27 soruda beş profil de yeniden çalıştırıldı. Yeni sorular, sonuçlar alınmadan önce 7d49d21 sürümünde kaydedildi. Önceki testle benzer görev kalıpları içerir ve uzun bağlamı kapsamaz. Her profil birer kez ölçüldü. Bu küçük kümelerdeki puan ve süre farkları genel bir üstünlüğü kanıtlamaz.

## Çalıştırma ve kanıtlar

[Kurulum ve deney adımları](docs/light_trials.md) · [60 sorunun yanıtları](reports/light_comparison.csv) · [27 yeni sorunun yanıtları](reports/fresh/light_comparison.csv) · [Yeni sorular](benchmarks/fresh.tsv)

Yerel ağırlıklarla iki yönün kalibrasyonu hazırsa aşağıdaki komutlar proje kökünde çalışır.

```sh
target/release/medusa specialist "Rust ile bir diziyi nasıl ters çeviririm?"
target/release/medusa adaptive "Bir örnekle açıkla."
bash benchmarks/light_trials.sh
```
