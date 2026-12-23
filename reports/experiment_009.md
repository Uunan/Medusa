# Medusa · İkinci seri sonuçları

**En başarılı birleşik profil light, 31/60.** Önceki reverse 30/60, Gemma 32/60 ve Qwen 27/60. Birleşik koşular arasında 1 soru (1,67 yüzde puan) iyileşme var. Süre ve bellek bakımından kazanç yok. Gemma'nın kaçırdığı sorulardan hiçbiri light ile çözülmedi. Başarı artışı, 6 numaralı mantık sorusunun yeniden doğru yanıtlanmasından kaynaklanıyor. Gemma'nın doğru yanıtı “sought” olan 25 numaralı soruda light “Searched” üretti.

Gemma → Qwen → Gemma yolunda her iki ridge dönüşümünün katsayısı 0,05 yapıldı. Kalibrasyon medyanının %20'si üst sınır olarak korundu. Göreli ekleme normunun medyanı gidişte %2,74, dönüşte %1,90 oldu. Aktarım küçüldükçe kaybın azalması, bu örneklerde güçlü eklemelerin yararlı temsilleri bozabildiği hipoteziyle uyumlu. Bilgi kapasitesi artışı için kanıt yok. Yöntem önceki iki kayıp incelendikten sonra seçildi. Aynı 60 sorunun tekrar kullanılması nedeniyle bir doğru farkı genellemeye kanıt sayılmamalı.

[Bağımsız sıralı üretim](experiment_007.md) iki başlangıç sırasını da ölçüyor. Gemma başlayınca 23, Qwen başlayınca 19 doğru elde edildi. Tek token üretimi diğer tokenizer için birden çok parçaya bölünebilir. Ortak yanıtın baytları korundu. Kayıtlar 120 yanıtta 793 token seçiminin sırasını doğruluyor. İlk model tek görünür token üretince ikinci modelin bitiş seçmesi mümkün. İkinci modelin istemi işlemesi adım hızına dahildir. Uçtan uca süre daha açıklayıcıdır.

[Diğer köprüler](experiment_008.md) ve [soru bazında sonuçlar](paired.csv) ayrıca kayıtlı. Temel modeller ve reverse önceki seriden alındı. Herhangi bir tam ortak koşuda iki temel modelin de kaçırdığı 22 sorudan çözülen olmadı. Burada ölçülenler yalnızca bu kısa yanıt testine aittir. Her yöntemin tek koşusu var. Sonraki araştırma için alıcının tek başına kararsız kaldığı adımlarda aktarımı açan bir kapı ve ayrı, önceden görülmemiş bir sınama seti önerilir.


Apple M1, 8 GiB, CPU, Q4_K_M. Her sistem ayrı süreçte çalıştı. Model yüklemesi hariç, ilk sorgu dahil. Süreler saniye. İlk token süresine şablon ve tokenizasyon dahil. Üretim hızı ilk token sonrası adımların toplam süreye bölümü, varsa durdurma adımı dahil. RSS süreç tepe değeridir, Metal bellek tahsisini ayrı ölçmez.

|Sistem|Doğru|Başarı|İlk token ort.|Token/sn|Yanıt ort.|RSS MiB|Çıkarım hatası|Sınıra ulaştı|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|gemma|32/60|53.3%|2.798|14.55|3.295|3633|0.0%|2|
|qwen|27/60|45.0%|2.104|19.95|2.286|2658|0.0%|1|
|reverse|30/60|50.0%|3.669|13.77|4.168|4536|0.0%|2|
|alt-g|23/60|38.3%|3.247|2.28|6.206|3913|0.0%|6|
|alt-q|19/60|31.7%|2.139|1.72|5.784|4099|0.0%|5|
|consensus|30/60|50.0%|4.089|8.91|4.893|4080|0.0%|3|
|light|31/60|51.7%|3.979|12.97|4.546|4632|0.0%|2|

|Alan (6 soru)|gemma|qwen|reverse|alt-g|alt-q|consensus|light|
|---|---:|---:|---:|---:|---:|---:|---:|
|knowledge|4|3|4|4|3|4|4|
|logic|4|3|3|4|2|3|4|
|math|1|2|1|1|1|1|1|
|tr|5|3|5|3|2|5|5|
|en|5|4|4|4|3|4|4|
|code|4|4|4|4|3|4|4|
|debug|2|3|2|3|0|2|2|
|algorithm|1|1|1|0|0|1|1|
|long|6|4|6|0|5|6|6|
|multi|0|0|0|0|0|0|0|

Her soru eşit ağırlıklı. Açgözlü seçim, 20 token sınırı, Qwen düşünme modu kapalı. Kod, hata ayıklama ve algoritma puanları 416 pozitif girdi çifti üzerinde tamsayı ifadesi eşdeğerliğini ölçer. Diğer yanıtlar kısa referanslarla karşılaştırılır. Uzun bağlam testi 140 kayıt içinde anahtar arar. Bu testler kapsamlı yazılım üretimini, serbest anlatımı veya tam bağlam sınırını ölçmez. Öznel puan verilmedi.

## reverse

İki temel modelin de kaçırdığı yeni doğrular []. Qwen karşısında kazanılanlar [1, 3, 19, 23, 29, 35, 39, 45, 49, 52], kaybedilenler [5, 17, 25, 33, 37, 38, 44].

## alt-g

İki temel modelin de kaçırdığı yeni doğrular []. Qwen karşısında kazanılanlar [1, 3, 6, 19, 29, 35, 39], kaybedilenler [5, 17, 20, 24, 30, 37, 44, 48, 50, 51, 53].

## alt-q

İki temel modelin de kaçırdığı yeni doğrular []. Qwen karşısında kazanılanlar [35, 49], kaybedilenler [11, 17, 21, 28, 32, 33, 37, 38, 41, 44].

## consensus

İki temel modelin de kaçırdığı yeni doğrular []. Qwen karşısında kazanılanlar [1, 3, 19, 23, 29, 35, 39, 45, 49, 52], kaybedilenler [5, 17, 25, 33, 37, 38, 44].

## light

İki temel modelin de kaçırdığı yeni doğrular []. Qwen karşısında kazanılanlar [1, 3, 6, 19, 23, 29, 35, 39, 45, 49, 52], kaybedilenler [5, 17, 25, 33, 37, 38, 44].
## Aynı on soruda karşılaştırma

Her kategorinin ilk sorusu. Kısa denemelerden tam test başarısı tahmin edilmemiştir. Bellek süreç boyunca en yüksek RSS değeridir.

|Profil|Doğru / 10|İlk token (sn)|Yanıt (sn)|Adım/sn|RSS MiB|Hata|
|---|---:|---:|---:|---:|---:|---:|
|gemma|6|2.75|3.22|14.64|3633|0|
|qwen|5|2.06|2.17|22.33|2658|0|
|reverse|5|3.76|4.23|14.52|4536|0|
|alt-g|3|3.30|6.47|2.99|3913|0|
|alt-q|5|2.12|5.38|1.50|4099|0|
|attention_panel|5|3.97|4.50|12.79|4233|0|
|innovation_panel|5|4.00|4.52|13.35|4465|0|
|consensus|5|4.18|5.07|7.54|4080|0|
|light|6|4.01|4.53|13.19|4632|0|

## Gemma ile farklar

- reverse için kazanılanlar [], kaybedilenler [6, 25].
- alt-g için kazanılanlar [33, 38], kaybedilenler [20, 23, 24, 30, 45, 48, 49, 50, 51, 52, 53].
- alt-q için kazanılanlar [5], kaybedilenler [1, 3, 6, 11, 19, 21, 23, 28, 29, 32, 39, 41, 45, 52].
- consensus için kazanılanlar [], kaybedilenler [6, 25].
- light için kazanılanlar [], kaybedilenler [25].

Ek oy 8 yanıtta toplam 9 token seçimini değiştirdi.
