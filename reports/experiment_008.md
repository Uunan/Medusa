# Medusa · İkinci deney serisi

**Yeni yöntemler tek Gemma'yı geçmedi.** Aynı 60 soruda `consensus` ve önceki `reverse` tam olarak aynı soruları çözdü. Yeni yöntem 30/60 doğruyla Gemma'nın 2 soru gerisinde, Qwen'in 3 soru önünde. Ortalama yanıt süresi önceki köprüden 0,725 sn uzun. Daha yüksek puan getirmediği için daha hızlı olan reverse korundu.

[Sıralı üretim](experiment_007.md) Gemma başlayınca 23/60, Qwen başlayınca 19/60 verdi. İki temel modelin de çözemediği 22 sorudan hiçbirini bu üç tam koşu çözemedi. [Eşlenmiş yanıtlar](paired.csv) ve [yöntemler](../docs/round_two.md) ayrıca incelenebilir.

Gemma, Qwen ve reverse önceki serinin kayıtlarıdır. Ortak kısa yanıt kuralı ve 20 token sınırı geçerlidir. Hızlar tek koşuda ve değişken arka plan yükünde ölçüldü. Sıralı üretimde ikinci modelin ön işlemesi ilk token sonrasına dahildir. Bu nedenle sistemleri karşılaştırırken toplam süre özellikle önemlidir. Test kümesi geliştirme sırasında görüldüğü için genel zekâ değişimi çıkarılamaz.

Apple M1, 8 GiB, CPU, Q4_K_M. Her sistem ayrı süreçte çalıştı. Model yüklemesi hariç, ilk sorgu dahil. Süreler saniye. İlk token süresine şablon ve tokenizasyon dahil. Üretim hızı ilk token sonrası adımların toplam süreye bölümü, varsa durdurma adımı dahil. RSS süreç tepe değeridir, Metal bellek tahsisini ayrı ölçmez.

|Sistem|Doğru|Başarı|İlk token ort.|Token/sn|Yanıt ort.|RSS MiB|Çıkarım hatası|Sınıra ulaştı|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|gemma|32/60|53.3%|2.798|14.55|3.295|3633|0.0%|2|
|qwen|27/60|45.0%|2.104|19.95|2.286|2658|0.0%|1|
|reverse|30/60|50.0%|3.669|13.77|4.168|4536|0.0%|2|
|alt-g|23/60|38.3%|3.247|2.28|6.206|3913|0.0%|6|
|alt-q|19/60|31.7%|2.139|1.72|5.784|4099|0.0%|5|
|consensus|30/60|50.0%|4.089|8.91|4.893|4080|0.0%|3|

|Alan (6 soru)|gemma|qwen|reverse|alt-g|alt-q|consensus|
|---|---:|---:|---:|---:|---:|---:|
|knowledge|4|3|4|4|3|4|
|logic|4|3|3|4|2|3|
|math|1|2|1|1|1|1|
|tr|5|3|5|3|2|5|
|en|5|4|4|4|3|4|
|code|4|4|4|4|3|4|
|debug|2|3|2|3|0|2|
|algorithm|1|1|1|0|0|1|
|long|6|4|6|0|5|6|
|multi|0|0|0|0|0|0|

Her soru eşit ağırlıklı. Açgözlü seçim, 20 token sınırı, Qwen düşünme modu kapalı. Kod, hata ayıklama ve algoritma puanları 416 pozitif girdi çifti üzerinde tamsayı ifadesi eşdeğerliğini ölçer. Diğer yanıtlar kısa referanslarla karşılaştırılır. Uzun bağlam testi 140 kayıt içinde anahtar arar. Bu testler kapsamlı yazılım üretimini, serbest anlatımı veya tam bağlam sınırını ölçmez. Öznel puan verilmedi.

## reverse

İki temel modelin de kaçırdığı yeni doğrular []. Qwen karşısında kazanılanlar [1, 3, 19, 23, 29, 35, 39, 45, 49, 52], kaybedilenler [5, 17, 25, 33, 37, 38, 44].

## alt-g

İki temel modelin de kaçırdığı yeni doğrular []. Qwen karşısında kazanılanlar [1, 3, 6, 19, 29, 35, 39], kaybedilenler [5, 17, 20, 24, 30, 37, 44, 48, 50, 51, 53].

## alt-q

İki temel modelin de kaçırdığı yeni doğrular []. Qwen karşısında kazanılanlar [35, 49], kaybedilenler [11, 17, 21, 28, 32, 33, 37, 38, 41, 44].

## consensus

İki temel modelin de kaçırdığı yeni doğrular []. Qwen karşısında kazanılanlar [1, 3, 19, 23, 29, 35, 39, 45, 49, 52], kaybedilenler [5, 17, 25, 33, 37, 38, 44].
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

## Gemma ile farklar

- reverse için kazanılanlar [], kaybedilenler [6, 25].
- alt-g için kazanılanlar [33, 38], kaybedilenler [20, 23, 24, 30, 45, 48, 49, 50, 51, 52, 53].
- alt-q için kazanılanlar [5], kaybedilenler [1, 3, 6, 11, 19, 21, 23, 28, 29, 32, 39, 41, 45, 52].
- consensus için kazanılanlar [], kaybedilenler [6, 25].

Ek oy 8 yanıtta toplam 9 token seçimini değiştirdi.

## Önceki kayıpların kontrolü

Her iki köprünün de kaybettiği iki soru sonuçlar görüldükten sonra seçildi. Gemma'nın istemi yine iki adımda işlendi. Aynı Qwen geçişi çalıştırıldı.

|Soru ID|Gemma|Sıfır aktarım|Ridge 0,05|Önceki reverse|Consensus|
|---|---|---|---|---|---|
|6, mantık|No|No|No|Yes|Yes|
|25, seek geçmiş zaman|Sought|Sought|Searched|Searched|Searched|

Sıfır aktarımda her iki doğru da geri geldi. Bu iki örnekte tek başına bölünmüş istem işleme kaybı açıklamıyor. Düşük katsayıyla mantık sorusu düzeldi. İngilizce sorusunda Gemma'ya dönen güncellemenin göreli normu yalnızca %1,94 iken yanıt yine değişti. Bu iki soruluk seçilmiş karşılaştırma genelleme ölçümü değildir. [Sıfır aktarım kayıtları](reverse-control_probe.jsonl) ve [düşük katsayı kayıtları](light_probe.jsonl) arşivlendi.
