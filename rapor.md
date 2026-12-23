# Medusa — Sıralı token üretimi ve çift yönlü köprü deneyleri

23 Aralık 2026 · Deneyler 007, 008 ve 009

**Gemma tek başına 32/60 ile en yüksek puanı aldı.** En iyi birleşik yöntem olan Light 31/60, Qwen tek başına 27/60 aldı. Light, önceki en iyi köprüye göre bir doğru kazandı. Gemma’nın kaçırdığı hiçbir soruyu çözemedi.

Her token’da model değiştirmek başarıyı düşürdü. Gemma başladığında 23, Qwen başladığında 19 soru doğru yanıtlandı. İki temel modelin de kaçırdığı 22 sorudan hiçbirini tam test edilen ortak yöntemler çözemedi.

## 1. Performans ve doğruluk

Apple M1, 8 GiB birleşik bellek ve dört CPU iş parçacığı kullanıldı. Yerel ağırlıkların Q4_K_M kopyalarıyla çalışıldı. Her sistem ayrı bir süreçte ölçüldü. Model yükleme süresi hariç, ilk sorgu dahil edildi. Gemma, Qwen ve Reverse değerleri önceki deney serisinden alındı.

| Sistem | Doğru | Başarı | İlk token (sn) | Adım/sn | Yanıt (sn) | Tepe RSS (MiB) | 20 token sınırına ulaşan |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gemma | 32/60 | 53,3% | 2,798 | 14,55 | 3,295 | 3633 | 2 |
| Qwen | 27/60 | 45,0% | 2,104 | 19,95 | 2,286 | 2658 | 1 |
| Reverse | 30/60 | 50,0% | 3,669 | 13,77 | 4,168 | 4536 | 2 |
| Sıralı, Gemma başlıyor | 23/60 | 38,3% | 3,247 | 2,28 | 6,206 | 3913 | 6 |
| Sıralı, Qwen başlıyor | 19/60 | 31,7% | 2,139 | 1,72 | 5,784 | 4099 | 5 |
| Consensus | 30/60 | 50,0% | 4,089 | 8,91 | 4,893 | 4080 | 3 |
| Light | 31/60 | 51,7% | 3,979 | 12,97 | 4,546 | 4632 | 2 |

İlk token ve yanıt süreleri ortalamadır. İlk token süresine şablon hazırlama ve tokenizasyon dahildir. Adım hızı ilk token sonrasındaki üretim ve varsa bitiş kararını kapsar. RSS, sürecin en yüksek yerleşik bellek kullanımıdır. Tüm tam koşularda kaydedilen çıkarım hatası oranı %0’dır.

Sıralı üretimde ikinci model, istemi ilk token çıktıktan sonra işler. Bu süre adım hızına yansır. Kullanıcının bekleme süresini karşılaştırmak için toplam yanıt süresi daha açıklayıcıdır.

## 2. Alanlara göre doğru sayıları

Her alanda altı soru vardır. Sıralı G ve Sıralı Q sütunları ilk token’ı hangi modelin ürettiğini gösterir.

| Alan | Gemma | Qwen | Reverse | Sıralı G | Sıralı Q | Consensus | Light |
|---|---:|---:|---:|---:|---:|---:|---:|
|Genel bilgi|4|3|4|4|3|4|4|
|Mantık|4|3|3|4|2|3|4|
|Matematik|1|2|1|1|1|1|1|
|Türkçe|5|3|5|3|2|5|5|
|İngilizce|5|4|4|4|3|4|4|
|Kodlama|4|4|4|4|3|4|4|
|Hata ayıklama|2|3|2|3|0|2|2|
|Algoritma|1|1|1|0|0|1|1|
|Uzun bağlam|6|4|6|0|5|6|6|
|Çok aşamalı problem|0|0|0|0|0|0|0|

Tüm sistemler çok aşamalı problemlerde 0/6 aldı. Qwen matematikte 2/6 ile diğer tam koşuların önündeydi. Light, Gemma’nın İngilizce dışındaki tüm kategori puanlarını korudu.

## 3. Deney 007 — Sırayla birer token üretme

Bu deneyde gizli durum köprüsü kapalıydı. İki model aynı soruyu kendi sohbet şablonu ve önbelleğiyle işledi. Bir model token seçtiğinde ürettiği baytlar diğer modelin tokenizer’ıyla yeniden kodlandı. Parça birden fazla girdi token’ına ayrılsa da sıradaki model yalnızca bir yeni token seçti. İlk bitiş işareti ortak yanıtı sonlandırdı.

120 yanıtta 793 görünür token’ın üretim sırası ve aktarılan baytların korunduğu doğrulandı. Aktarım hatası kaydedilmedi.

| Ölçüm | Gemma başlıyor | Qwen başlıyor |
|---|---:|---:|
| Gemma’nın ürettiği token | 230 | 191 |
| Qwen’in ürettiği token | 181 | 191 |
| İkisinin de görünür parça ürettiği yanıt | 44/60 | 60/60 |
| Başlayan modele göre kazanılan soru | 2 | 2 |
| Başlayan modele göre kaybedilen soru | 11 | 10 |
| Kısa istemlerde ortalama yanıt | 2,41 sn | 1,99 sn |
| Uzun istemlerde ortalama yanıt | 40,36 sn | 39,89 sn |

**Başlangıç sırası değişince 22 sorunun doğruluk sonucu değişti.** Gemma’nın başladığı koşu genel toplamda dört soru öndeydi. Uzun bağlamda ise Gemma başlangıcı 0/6, Qwen başlangıcı 5/6 aldı. Örneğin 50 numaralı sorunun doğru yanıtı `9154` idi. Gemma başlayınca `9154 9154`, Qwen başlayınca `9154` üretildi. Bu örnek, yanıtı zamanında bitirmenin puanı nasıl etkilediğini gösteriyor.

## 4. Deney 008 — Yeni köprüler ve ortak token seçimi

Köprülü profillerde Gemma’nın 10. blok durumu Qwen’e aktarıldı. Qwen’in 16. blok durumu Gemma’ya geri taşındı. Son yanıtı Gemma üretti. Uzun sorularda Gemma tüm istemi, Qwen son 192 UTF-8 baytını ve aktarılan gizli durumu gördü.

- **Reverse** iki yönde ayrı ridge regresyonu kullanır. Önceki serinin en iyi birleşik yöntemidir.
- **Attention** 40 kalibrasyon örneğinde benzer gizli durumları bulur ve karşı modeldeki eşleşen durumların ağırlıklı ortalamasını aktarır.
- **Innovation** dönüş sinyalinden Gemma’nın kendi önceki durumuyla tahmin edilebilen kısmı çıkarır.
- **Consensus** Innovation köprüsüne ek olarak, kısa istemlerde ilk sekiz token kararı sırasında Gemma’nın yakın puanlı adaylarını Qwen’in ilk bayt olasılıklarıyla yeniden sıralar.

Consensus sekiz yanıtta dokuz token seçimini değiştirdi. Reverse ile aynı 30 soruyu doğru yanıtladı. Ortalama yanıt süresi 4,168 saniyeden 4,893 saniyeye çıktı.

### Her kategorinin ilk sorusundan oluşan kontrol kümesi

Attention ve Innovation yalnızca bu on soruda denendi. Tam test sonuçlarıyla doğrudan karşılaştırılmamalıdır.

|Profil|Doğru / 10|İlk token (sn)|Yanıt (sn)|Adım/sn|RSS MiB|Hata|
|---|---:|---:|---:|---:|---:|---:|
|gemma|6|2,75|3,22|14,64|3633|0|
|qwen|5|2,06|2,17|22,33|2658|0|
|reverse|5|3,76|4,23|14,52|4536|0|
|alt-g|3|3,30|6,47|2,99|3913|0|
|alt-q|5|2,12|5,38|1,50|4099|0|
|attention_panel|5|3,97|4,50|12,79|4233|0|
|innovation_panel|5|4,00|4,52|13,35|4465|0|
|consensus|5|4,18|5,07|7,54|4080|0|
|light|6|4,01|4,53|13,19|4632|0|

### Kaybedilen iki sorunun kontrolü

Reverse ve Consensus yöntemlerinin Gemma’ya göre kaybettiği iki soru sonuçlar görüldükten sonra seçildi. Kontrolde aynı iki aşamalı istem işleme ve Qwen geçişi korundu. Yalnızca aktarılan vektörlerin büyüklüğü değiştirildi.

| Soru | Gemma | Sıfır aktarım | Reverse | Consensus | Light |
|---|---|---|---|---|---|
| 6 — Mantık | No | No | Yes | Yes | No |
| 25 — “seek” fiilinin geçmiş zamanı | Sought | Sought | Searched | Searched | Searched |

Aktarım kapatılınca iki doğru da geri geldi. Bu iki örnekte istemin iki aşamada işlenmesi tek başına kaybı açıklamıyor.

## 5. Deney 009 — Düşük katsayılı Light köprüsü

Her iki ridge dönüşümünün katsayısı 0,05’e indirildi. Hedef katmanın kalibrasyon örneklerindeki medyan normunun %20’si üst sınır olarak korundu. Alıcı durumuna göre eklenen vektörün medyan büyüklüğü Gemma’dan Qwen’e %2,74, dönüşte %1,90 oldu.

Light, 6 numaralı mantık sorusunu geri kazandı. 25 numaralı İngilizce sorusunda hata sürdü. Böylece önceki köprüye göre **bir soru, yani 1,67 yüzde puan** iyileşme sağlandı. Ortalama yanıt süresi 0,378 saniye, tepe bellek kullanımı 96 MiB arttı.

## 6. Sonuçların sınırları ve sonraki adım

Her koşuda aynı 60 soru, açgözlü token seçimi ve 20 token çıkış sınırı kullanıldı. Qwen’in düşünme modu kapalıydı. Kodlama, hata ayıklama ve algoritma görevlerinde tamsayı ifadeleri 416 pozitif girdi çiftinde çalıştırıldı. Diğer yanıtlar kısa referanslarla karşılaştırıldı. Uzun bağlam görevleri 140 kayıt içinde değer bulmayı ölçtü.

Her yöntem bir kez çalıştırıldı. Arka plan yükü değişebildiği için küçük süre farkları kesin hız kazanımı olarak yorumlanmamalı. Yanıt biçimi puanı etkileyebilir. Aynı sorular yöntem seçimi sırasında da görüldü. Bu nedenle bir soruluk iyileşme, yeni görevlerde genel zekâ artışının kanıtı değildir.

**Bu testte doğruluk için Gemma, hız için Qwen, çift yönlü aktarım araştırması için Light öne çıktı.** Bir sonraki deneyde aktarımı yalnızca alıcı modelin kararsız kaldığı adımlarda açmak ve sonucu önceden görülmemiş sorularda sıfır aktarım kontrolüyle karşılaştırmak önerilir.
