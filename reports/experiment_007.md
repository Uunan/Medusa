# Medusa ölçümleri

Apple M1, 8 GiB, CPU, Q4_K_M. Her sistem ayrı süreçte çalıştı. Model yüklemesi hariç, ilk sorgu dahil. Süreler saniye. İlk token süresine şablon ve tokenizasyon dahil. Üretim hızı ilk token sonrası adımların toplam süreye bölümü, varsa durdurma adımı dahil. RSS süreç tepe değeridir, Metal bellek tahsisini ayrı ölçmez.

|Sistem|Doğru|Başarı|İlk token ort.|Token/sn|Yanıt ort.|RSS MiB|Çıkarım hatası|Sınıra ulaştı|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|gemma|32/60|53.3%|2.798|14.55|3.295|3633|0.0%|2|
|qwen|27/60|45.0%|2.104|19.95|2.286|2658|0.0%|1|
|alt-g|23/60|38.3%|3.247|2.28|6.206|3913|0.0%|6|
|alt-q|19/60|31.7%|2.139|1.72|5.784|4099|0.0%|5|

|Alan (6 soru)|gemma|qwen|alt-g|alt-q|
|---|---:|---:|---:|---:|
|knowledge|4|3|4|3|
|logic|4|3|4|2|
|math|1|2|1|1|
|tr|5|3|3|2|
|en|5|4|4|3|
|code|4|4|4|3|
|debug|2|3|3|0|
|algorithm|1|1|0|0|
|long|6|4|0|5|
|multi|0|0|0|0|

Her soru eşit ağırlıklı. Açgözlü seçim, 20 token sınırı, Qwen düşünme modu kapalı. Kod, hata ayıklama ve algoritma puanları 416 pozitif girdi çifti üzerinde tamsayı ifadesi eşdeğerliğini ölçer. Diğer yanıtlar kısa referanslarla karşılaştırılır. Uzun bağlam testi 140 kayıt içinde anahtar arar. Bu testler kapsamlı yazılım üretimini, serbest anlatımı veya tam bağlam sınırını ölçmez. Öznel puan verilmedi.

## alt-g

İki temel modelin de kaçırdığı yeni doğrular []. Qwen karşısında kazanılanlar [1, 3, 6, 19, 29, 35, 39], kaybedilenler [5, 17, 20, 24, 30, 37, 44, 48, 50, 51, 53].

## alt-q

İki temel modelin de kaçırdığı yeni doğrular []. Qwen karşısında kazanılanlar [35, 49], kaybedilenler [11, 17, 21, 28, 32, 33, 37, 38, 41, 44].
## Token sırası denetimi

### alt-g

Gemma 230, Qwen 181 görünür token üretti. 44 yanıtta ikisi de en az bir parça yazdı. 0 aktarım veya çıkarım hatası kaydedildi.

Başlayan modelin tek başına verdiği yanıta göre kazanılan soru ID’leri [33, 38], kaybedilenler [20, 23, 24, 30, 45, 48, 49, 50, 51, 52, 53]. İki temel modelin de kaçırdığı yeni doğrular [].

Kısa istemlerde ortalama ilk token 1.11 sn, toplam yanıt 2.41 sn.

Uzun istemlerde ortalama ilk token 22.48 sn, toplam yanıt 40.36 sn.


### alt-q

Gemma 191, Qwen 191 görünür token üretti. 60 yanıtta ikisi de en az bir parça yazdı. 0 aktarım veya çıkarım hatası kaydedildi.

Başlayan modelin tek başına verdiği yanıta göre kazanılan soru ID’leri [35, 49], kaybedilenler [11, 17, 21, 28, 32, 33, 37, 38, 41, 44]. İki temel modelin de kaçırdığı yeni doğrular [].

Kısa istemlerde ortalama ilk token 0.56 sn, toplam yanıt 1.99 sn.

Uzun istemlerde ortalama ilk token 16.37 sn, toplam yanıt 39.89 sn.

Başlangıç sırası değiştiğinde 22 sorunun doğruluk sonucu değişti.

## Yorum

`alt-g` Gemma, `alt-q` Qwen ile başlayıp her adımda model değiştirir. Bu iki koşuda gizli durum köprüsü yoktur. Her aktarımda parçayı diğer tokenizer ile kodlayıp tekrar çözerek bayt eşitliği kontrol edildi. [Uygulama ayrıntıları](../docs/round_two.md) ve ham izler [Gemma başlangıcı](alt-g.jsonl), [Qwen başlangıcı](alt-q.jsonl) dosyalarında.

Gemma başlangıcı kendi temelinden 9, Qwen başlangıcı kendi temelinden 8 soru kaybetti. Gemma ile başlayan koşu genel olarak daha yüksek puan alırken uzun bağlamda 0/6, Qwen ile başlayan koşu 5/6 aldı. Örneğin 50 numaralı soruda hedef 9154 iken Gemma başlangıcı bunu iki kez yazdı, Qwen başlangıcı bir kez. Bu, yanıtı sonlandırma ve parça sınırlarının puanı etkileyebileceğini gösteriyor. Tüm kayıpları açıklamıyor.

İlk tokenı yalnızca başlayan model hesapladı. İkinci modelin tüm istemi işlemesi ikinci adıma kaldı. Tablodaki adım hızı bu hazırlığı ve bitiş kararını içerir. Sıralı üretimin maliyetini karşılaştırmak için ortalama toplam süreyi dikkate alın. Bunlar tek koşunun süreleri. İlk deneylerdeki temel model kayıtları kullanıldı. Donanım aynı, arka plan yükü değişebilir.
