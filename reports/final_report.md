# Medusa · İlk deney serisi

**İki yönlü aktarım çalıştı. En güçlü tek modeli geçemedi.** En başarılı birleşik koşu olan `reverse` 30/60 aldı. Gemma'ya göre 3,33 yüzde puan geride, Qwen'e göre 5 puan ileride. Gemma'nın doğru bildiği 6 ve 25 numaralı soruları kaybetti. Gemma'ya yeni doğru eklemedi. Tam ölçülen üç birleşik yöntem de iki temel modelin birlikte kaçırdığı sorulardan hiçbirini çözemedi.

`medusa` ilk deneyin yüksek kazançlı ridge profili, `bounded-cca` sınırlı CCA, `reverse` ise Gemma'nın yanıt ürettiği sınırlı ridge profilidir. Doğruluğa öncelik veriliyorsa bu örneklemde tek Gemma, birleşik araştırma için reverse önerilir. [Alan bazında süreler ve doğruluk](categories.csv) ile [temel ölçüm](baseline_report.md) ayrı kaydedildi.


Apple M1, 8 GiB, CPU, Q4_K_M. Her sistem ayrı süreçte çalıştı. Model yüklemesi hariç, ilk sorgu dahil. Süreler saniye. İlk token süresine şablon ve tokenizasyon dahil. Üretim hızı ilk token sonrası adımların toplam süreye bölümü, varsa durdurma adımı dahil. RSS süreç tepe değeridir, Metal bellek tahsisini ayrı ölçmez.

|Sistem|Doğru|Başarı|İlk token ort.|Token/sn|Yanıt ort.|RSS MiB|Çıkarım hatası|Sınıra ulaştı|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|gemma|32/60|53.3%|2.798|14.55|3.295|3633|0.0%|2|
|qwen|27/60|45.0%|2.104|19.95|2.286|2658|0.0%|1|
|medusa|17/60|28.3%|3.466|22.00|3.579|4401|0.0%|0|
|bounded-cca|23/60|38.3%|3.295|18.30|3.493|4256|0.0%|2|
|reverse|30/60|50.0%|3.669|13.77|4.168|4536|0.0%|2|

|Alan (6 soru)|gemma|qwen|medusa|bounded-cca|reverse|
|---|---:|---:|---:|---:|---:|
|knowledge|4|3|2|3|4|
|logic|4|3|3|3|3|
|math|1|2|2|2|1|
|tr|5|3|1|3|5|
|en|5|4|1|4|4|
|code|4|4|1|2|4|
|debug|2|3|2|2|2|
|algorithm|1|1|1|0|1|
|long|6|4|4|4|6|
|multi|0|0|0|0|0|

Her soru eşit ağırlıklı. Açgözlü seçim, 20 token sınırı, Qwen düşünme modu kapalı. Kod, hata ayıklama ve algoritma puanları 416 pozitif girdi çifti üzerinde tamsayı ifadesi eşdeğerliğini ölçer. Diğer yanıtlar kısa referanslarla karşılaştırılır. Uzun bağlam testi 140 kayıt içinde anahtar arar. Bu testler kapsamlı yazılım üretimini, serbest anlatımı veya tam bağlam sınırını ölçmez. Öznel puan verilmedi.

## medusa

İki temel modelin de kaçırdığı yeni doğrular []. Qwen karşısında kazanılanlar [], kaybedilenler [0, 20, 22, 24, 25, 28, 30, 31, 33, 37].

## bounded-cca

İki temel modelin de kaçırdığı yeni doğrular []. Qwen karşısında kazanılanlar [], kaybedilenler [32, 33, 37, 44].

## reverse

İki temel modelin de kaçırdığı yeni doğrular []. Qwen karşısında kazanılanlar [1, 3, 19, 23, 29, 35, 39, 45, 49, 52], kaybedilenler [5, 17, 25, 33, 37, 38, 44].

## İletişim kanıtı

[Üç bağımsız istemde yönleri ayrı ayrı açıp kapatma](experiment_005.md) deneyi, Qwen → Gemma sinyalinin karşı modelin ara durumunu değiştirdiğini gösterdi. Dönüş kapalıyken bu sinyalin Qwen logitlerine etkisi sıfırdı. Dönüş açıkken sinyal Qwen logitlerini göreli L2 ölçüsünde %3,78–5,15 değiştirdi. İki ayrı yanıt üretilmedi. Bu bulgu hesap grafikleri arasında nedensel etki gösteriyor. Anlamsal bilgi kazanımını kanıtlamıyor.

## Deneylerin yorumu

- [Envanter ve hazırlık](experiment_001.md) iki yoğun omurga ve farklı dikkat düzenleri gösterdi. MoE uzman nakli uygulanmadı. Orijinal BF16 ağırlıklar korunarak yalnızca metin dalları nicemlendi.
- [Temsil doğrulaması](experiment_002.md) ve [ters yön kalibrasyonu](experiment_006.md) sekiz ayırılmış örnekte her iki yönde en düşük hata oranını ridge ile verdi. Temsil uyumu görev başarısına doğrudan dönüşmedi.
- [Güçlü ridge](experiment_003.md) Qwen'e eklenen vektörün medyan normunu alıcı normunun %104'üne çıkardı. 10 doğru kaybedildi. [Küçük kontrol panelinde](experiment_004.md) aktarım kapalıyken 10 ham yanıt da Qwen ile eşleşti. Sınırlı ridge beş, Procrustes dört, yüksek kazançlı ridge iki doğru aldı.
- [Sınırlı CCA](experiment_005.md) yüksek kazançlı ridge'e göre 6 doğru geri kazandı. Qwen'in çözdüğü 32, 33, 37 ve 44 numaralı kod ve algoritma görevlerini kaybetti. Bu sırada hem aktarım büyüklüğü hem yöntem değişti.
- Aynı sorularda iki temel modelin de doğru olduğu 21, yalnızca Gemma'nın doğru olduğu 11, yalnızca Qwen'in doğru olduğu 6, ikisinin de kaçırdığı 22 örnek var. 38/60 doğruyu hangi modelin bildiği önceden bilinseydi elde edilebilecek sayıdır. Çalışan bir yönlendirici puanı değildir.

## Sınırlamalar ve sonraki deney

Tek M1'de tek koşu, her alanda altı soru, kesin kısa yanıt biçimi, 20 çıktı token'ı ve kısa program ifadeleri kullanıldı. Metal komut kuyruğu açılamadı. Süreler CPU'da, bazı arka plan derlemeleriyle ölçüldü. RSS süreç boyunca tepe değerdir. Sistem genelinde takas kullanımı gözlendi, tamamı Medusa'ya atfedilemez. Gecikme karşılaştırmasında tokenizasyon ve cevap uzunluğu farklılıkları önemlidir. Üretimde iki omurga her adımda çalışmadığı halde çift ön geçiş ilk token süresini artırdı.

Köprü yalnızca istem işlenirken çalışır. İkinci omurga uzun girdilerin son 192 UTF-8 baytını ve bir gizli durum güncellemesini görür. Yalnızca 40 eşlenmiş örneğin sağladığı en fazla 39 yön kullanılabilir. Ölçümlerden sonra deneyler aynı test kümesinde değiştirildi. Dolayısıyla bu bir geliştirme kümesidir. Geniş dil yeterliliği, tam yazılım üretimi, görsel beceri veya genelleme için yeterli değildir.

Sonraki deneyde yeni bir kör test kümesi ayrılmalı. Daha geniş bir kalibrasyon kümesiyle alıcının zaten temsil ettiği kısmı çıkaran bir köprü denenmeli. Sabit alıcı, tek tek değiştirilen katman ve kazanç, yanlış eşlenmiş donör ve sıfır aktarım kontrolleriyle karşılaştırılmalı. Donörün okunan son bloktan sonraki hesaplarını atlamak ilk token maliyetini azaltabilecek ayrı bir hız deneyidir.
