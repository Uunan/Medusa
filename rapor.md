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

---

# Dördüncü deney serisi · Yüksek-Ranklı Gizli Durum Çekmesi, Çapraz-Tokenizer Önek Füzyonu ve Semantik Yönlendirme

23–24 Aralık 2026 · Korunan 3. seri referansı: `specialist`

Dördüncü seride `specialist` ve `specialist-control` profilleri değiştirilmeden referans sürüm olarak korundu. Önceki serilerde gerçek bilgi aktarımını sınırlayan beş kök neden (rank-39 darboğazı, çift sayımlı ekleme, katman seçimi, donör erken çıkış eksikliği ve 1-baytlık konsensüs/anahtar-kelime kırılganlığı) izole edilip 3 kümede toplam **147 soru** (`DEV-60 + FRESH-27 + BLIND-60`) üzerinde kontrollü olarak ölçüldü.

## 147 soruluk tam özet (`DEV-60 + FRESH-27 + BLIND-60`)

|Profil|DEV-60|FRESH-27|BLIND-60 (kör)|**Toplam (147 soru)**|Not|
|---|---:|---:|---:|---:|---|
|gemma (tek model)|32/60 (%53,33)|14/27 (%51,85)|30/60 (%50,00)|76/147 (%51,70)|Referans|
|qwen (tek model)|27/60 (%45,00)|14/27 (%51,85)|29/60 (%48,33)|70/147 (%47,62)|Referans|
|dual-qwen-a0 (sabit Qwen, yönlendirme yok)|30/60 (%50,00)|17/27 (%62,96)|30/60 (%50,00)|77/147 (%52,38)|**Sabit alıcıda +7 doğru (Gemma’yı geçti)**|
|sem-pull-control (semantik yönlendirici, 0 aktarım)|34/60 (%56,67)|15/27 (%55,56)|30/60 (%50,00)|79/147 (%53,74)|Anahtar kelimesiz sıfır kontrol|
|sem-pull (saf gizli çekme, logit füzyonu yok)|32/60 (%53,33)|16/27 (%59,26)|30/60 (%50,00)|78/147 (%53,06)|`FRESH-27`’de novel `[7]`|
|specialist (3. seri referansı)|34/60 (%56,67)|16/27 (%59,26)|31/60 (%51,67)|81/147 (%55,10)|Korunan referans|
|medusa-v2 (semantik + gizli çekme + önek füzyonu)|34/60 (%56,67)|**17/27 (%62,96)**|31/60 (%51,67)|82/147 (%55,78)|`mismatch` 75/147 (**+7 fark**)|
|**sem-fusion (semantik + tam UTF-8 önek füzyonu)**|**35/60 (%58,33)**|**17/27 (%62,96)**|**32/60 (%53,33)**|**84/147 (%57,14)**|**3/3 kümede en yüksek · `+5 / -0` vs sıfır kontrol**|

## Öne çıkan bilimsel bulgular

1. **Örneklem ve rank ölçeklenmesi (`anchors_v2.tsv`, `N=620` benchmark-dışı ankor):** Kalibrasyon eğitim kümesini `N=32`’den `N=500`’e çıkarmak (120 ayrılmış doğrulama örneğinde) `Q16 → G16` göreli karesel hatasını **`0,5095 → 0,1848`** (kosinüs `0,701 → 0,907`), `G16 → Q16` hatasını **`0,4400 → 0,1696`** (kosinüs `0,754 → 0,914`) düzeyine indirdi ([layer_analysis.txt](reports/round_four/layer_analysis.txt)).
2. **İçeriğe bağlı saf gizli durum aktarımı + ilk ortak yeni çözüm:** Norm-koruyucu residual-pull (`h_new = ‖h‖ · unit(h + α(ŷ − h))`) ile `FRESH-27`’de hem sabit `Qwen` (`pull-qwen`, `15/27`, `mismatch` `13/27`) hem sabit `Gemma` (`pull-gemma`, `15/27`) iki tek modelin de kaçırdığı 7 numaralı soruyu (`GCD of 72 and 60?`, Gemma=`18`, Qwen=`6`) bağımsız olarak **`12`** biçiminde çözdü. Pertürbasyon arttıkça (`%6,6 → %21,3`) norm-eşlemeli `mismatch` `14 → 13 → 12 → 11 → 9`’a çökerken eşleşmiş `pull` `14–15` bandını korudu (`Matched − Mismatch = +1 → +4`). Bununla birlikte kör `BLIND-60` kümesinde güven kapılı saf `sem-pull` sıfır kayıpla `30/60` verdi (`+[] / -[]`); yani saf sürekli gizli durum aktarımının kör genelleme kazancı hâlâ sınırlıdır.
3. **Çapraz-tokenizer tam UTF-8 önek olasılık füzyonu (`sem-fusion` ve sabit alıcılı `dual-qwen-a0`):**
   - **`sem-fusion`**, 3 benchmark kümesinin 3’ünde de hem referans `specialist`’i (`35 vs 34`, `17 vs 16`, `32 vs 31`) hem de kendi sıfır-aktarım kontrolünü (`sem-pull-control`: `35 vs 34`, `17 vs 15`, `32 vs 30`) **sıfır kayıpla (`+5 / -0`)** geçti: toplam **`84/147` (%57,14)**.
   - **Yönlendirmesiz sabit alıcı (`dual-qwen-a0`):** `DEV-60`’ta `27 → 30` (`+[1: Tungsten, 29: Better, 35: 2*x+2*y]`), `FRESH-27`’de `14 → 17` (`+[7: 12, 12: taught, 22: ( (x + y) % 17 )]`, `mismatch` `11/27`), `BLIND-60`’ta `29 → 30` (`+[32, 35] -[14]`, `mismatch` `29/60`) ile toplam **`70 → 77/147`** (**+7 doğru**).
   - **Kör kümede `mismatch` analizi (dürüst bulgu):** `BLIND-60`’ta `sem-fusion` (`32/60`) `sem-fusion-mismatch`’ı (`31/60`, `+[37] -[]`) geçti. `sf-mismatch`’in `id=32` ve `id=35`’i de çözebilmesinin nedeni, `pick_mismatch`’in bu iki kod sorusu için farklı kategoriden olsa da yine ifade formatlı (`debug`/`algorithm`) bir donör seçip Qwen’i yanlış başlangıç token’ı (`7` veya `(`) dışına itmesidir; buna karşılık `sf-mismatch` içerik uyumsuzluğu yüzünden `id=37`’yi (`x%5 → ((x + 1) / 5) * 5 - x`) ve `dual-q-mm` Türkçe `id=20`’yi (`Kodlar → Açık`) bozdu.
4. **Donör erken çıkış (`specialist-fast`, bit-düzeyinde özdeş hızlanma):** `cb_eval` ile `l_out-16` sonrası katmanları ve `lm_head`’i atlamak `FRESH-27`’de `0.00e+00` farkla `16/27` koruyarak TTFT’yi `1,663 sn → 1,199 sn` (**-%27,9**), `BLIND-60`’ta `31/60` koruyarak TTFT’yi `2,681 sn → 2,346 sn` (**-%12,5**) düşürdü.
5. **Adversarial yönlendirici testi (`BLIND-60`):** 15 adversarial soru (dil adı içermeyen kod/matematik + teknik kelime içeren genel kültür/dil) üzerinde `specialist` anahtar-kelime yönlendiricisi alan ayrımında `44/60` (%73,3) alırken, yalnızca benchmark-dışı ankorlarla eğitilen semantik gizli-durum yönlendirici (`l_out-14`) **`59/60` (%98,3)** ile 15/15 adversarial soruyu doğru sınıflandırdı.

## 4. seri ayrıntılı tablolar

### DEV-60 (`reports/round_four/dev/summary.md`)

|Profil|Doğru|Başarı|İlk token (sn)|Yanıt (sn)|RSS (MiB)|Biçim/Muhakeme Hata|Kazanım/Kayıp (vs kendi kontrolü)|
|---|---:|---:|---:|---:|---:|---:|---|
|gemma / qwen (ref)|32 / 27|%53,33 / %45,00|2,798 / 2,104|3,295 / 2,286|3633 / 2658|2/26 · 3/30|Tek modeller|
|specialist (ref)|34/60|%56,67|3,630|3,953|4343|4/22|3. seri referans|
|sem-pull-control|34/60|%56,67|3,883|4,206|4154|3/23|Semantik yönlendirici, 0 aktarım|
|sem-pull / mismatch|32 / 32|%53,33 / %53,33|2,495 / 4,735|2,666 / 5,071|4149 / 4589|3/25|`-[25, 31]`|
|**sem-fusion**|**35/60**|**%58,33**|3,478|4,026|**4049**|2/23|**`+[35] -[]` (en yüksek DEV-60)**|
|medusa-v2 / mismatch|34 / 31|%56,67 / %51,67|**2,483** / 3,012|**2,790** / 3,265|4069 / 4353|2/24 · 2/27|`+[35] -[25]` (**+3 vs mm**)|
|dual-qwen-a0|30/60|%50,00|1,864|2,157|4127|1/29|Sabit Qwen +3 (`+[1, 29, 35] -[]`)|

### FRESH-27 (`reports/round_four/fresh/summary.md`)

|Profil|Doğru|Başarı|İlk token (sn)|Yanıt (sn)|RSS (MiB)|Kazanım/Kayıp (vs kendi kontrolü)|
|---|---:|---:|---:|---:|---:|---|
|gemma / qwen (ref)|14/27|%51,85|0,653 / 0,565|1,119 / 0,704|3731 / 2603|Tek modeller|
|specialist / control (ref)|16 / 15|%59,26 / %55,56|1,296 / 1,375|1,528 / 1,599|4453 / 4512|`+[20] -[]`|
|specialist-fast|16/27|%59,26|1,199|1,463|4572|Bit-özdeş erken çıkış|
|pull-qwen / ctrl / mismatch|15 / 14 / 13|%55,56 / %51,85 / %48,15|1,332|1,510|4200|Sabit Qwen, saf gizli çekme `+[7]` (novel!)|
|pull-gemma / ctrl / mismatch|15 / 14 / 14|%55,56 / %51,85 / %51,85|1,502|2,018|4046|Sabit Gemma, saf gizli çekme `+[7]` (novel!)|
|**dual-qwen-a0 / mismatch**|**17 / 11**|**%62,96 / %40,74**|1,470|1,901|4442|**Sabit Qwen +3 (`+[7, 12, 22] -[]`, +6 vs mm)**|
|sem-pull / ctrl / mismatch|16 / 15 / 14|%59,26 / %55,56 / %51,85|**0,929**|**1,073**|**4025**|Saf gizli çekme `+[7] -[]` (+2 vs mm)|
|**sem-fusion / mismatch**|**17 / 13**|**%62,96 / %48,15**|1,848|2,441|4032|**`+[7, 22] -[]` (novel `[7]`, +4 vs mm)**|
|**medusa-v2 / mismatch**|**17 / 13**|**%62,96 / %48,15**|0,987|1,243|4432|**`+[7, 22] -[]` (novel `[7]`, +4 vs mm)**|

### BLIND-60 — Tam Kör Değerlendirme (`reports/round_four/blind/summary.md`)

|Profil|Doğru|Başarı|İlk token (sn)|Yanıt (sn)|RSS (MiB)|Biçim/Muhakeme Hata|Kazanım/Kayıp (vs kendi kontrolü)|
|---|---:|---:|---:|---:|---:|---:|---|
|gemma|30/60|%50,00|1,799|2,075|3065|1/29|Tek model|
|qwen|29/60|%48,33|1,407|1,512|2665|2/29|Tek model|
|specialist (ref)|31/60|%51,67|2,681|2,904|4299|0/29|Alan ayrımı 44/60 (%73,3) · `+[] / -[]` vs ctrl|
|specialist-control (ref)|31/60|%51,67|2,510|2,715|4012|0/29|Sıfır aktarım referansı|
|specialist-fast|31/60|%51,67|**2,346**|**2,549**|4431|0/29|Bit-özdeş erken çıkış (-%12,5 TTFT)|
|sem-pull-control|30/60|%50,00|2,547|2,722|4384|2/28|**Alan ayrımı 59/60 (%98,3 · 15/15 adversarial)**|
|sem-pull / mismatch|30 / 30|%50,00 / %50,00|4,019 / 5,000|4,334 / 5,304|3640 / 4245|2/28|`+[] / -[]`|
|**sem-fusion / mismatch**|**32 / 31**|**%53,33 / %51,67**|4,025 / 4,797|4,620 / 5,339|4408 / 4534|2/26 · 2/27|**En yüksek BLIND-60 (`+[32, 35] -[]`, +1 vs mm)**|
|medusa-v2 / mismatch|31 / 31|%51,67 / %51,67|4,225 / 4,697|4,838 / 5,192|4022 / 4293|2/27|`+[32, 35] -[39]`|
|dual-qwen-a0 / mismatch|30 / 29|%50,00 / %48,33|3,021 / 3,687|3,454 / 4,055|4137 / 4389|3/27 · 2/29|Sabit Qwen +1 (`+[32, 35] -[14]`, +1 vs mm)|

Kanıtlar: [DEV-60 4. seri](reports/round_four/dev/summary.md) · [FRESH-27 4. seri](reports/round_four/fresh/summary.md) · [BLIND-60 tam sonuçlar](reports/round_four/blind/summary.md) · [Katman analizi](reports/round_four/layer_analysis.txt) · [Tekrar betiği](benchmarks/round_four.sh)

