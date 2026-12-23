# Medusa ölçümleri

Apple M1, 8 GiB, CPU, Q4_K_M. Her sistem ayrı süreçte çalıştı. Model yüklemesi hariç, ilk sorgu dahil. Süreler saniye. İlk token süresine şablon ve tokenizasyon dahil. Üretim hızı ilk token sonrası adımların toplam süreye bölümü, varsa durdurma adımı dahil. RSS süreç tepe değeridir, Metal bellek tahsisini ayrı ölçmez.

|Sistem|Doğru|Başarı|İlk token ort.|Token/sn|Yanıt ort.|RSS MiB|Çıkarım hatası|Sınıra ulaştı|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|gemma|32/60|53.3%|2.798|14.55|3.295|3633|0.0%|2|
|qwen|27/60|45.0%|2.104|19.95|2.286|2658|0.0%|1|
|medusa|17/60|28.3%|3.466|22.00|3.579|4401|0.0%|0|
|bounded-cca|23/60|38.3%|3.295|18.30|3.493|4256|0.0%|2|

|Alan (6 soru)|gemma|qwen|medusa|bounded-cca|
|---|---:|---:|---:|---:|
|knowledge|4|3|2|3|
|logic|4|3|3|3|
|math|1|2|2|2|
|tr|5|3|1|3|
|en|5|4|1|4|
|code|4|4|1|2|
|debug|2|3|2|2|
|algorithm|1|1|1|0|
|long|6|4|4|4|
|multi|0|0|0|0|

Her soru eşit ağırlıklı. Açgözlü seçim, 20 token sınırı, Qwen düşünme modu kapalı. Kod, hata ayıklama ve algoritma puanları 416 pozitif girdi çifti üzerinde tamsayı ifadesi eşdeğerliğini ölçer. Diğer yanıtlar kısa referanslarla karşılaştırılır. Uzun bağlam testi 140 kayıt içinde anahtar arar. Bu testler kapsamlı yazılım üretimini, serbest anlatımı veya tam bağlam sınırını ölçmez. Öznel puan verilmedi.

## medusa

İki temel modelin de kaçırdığı yeni doğrular []. Qwen karşısında kazanılanlar [], kaybedilenler [0, 20, 22, 24, 25, 28, 30, 31, 33, 37].

## bounded-cca

İki temel modelin de kaçırdığı yeni doğrular []. Qwen karşısında kazanılanlar [], kaybedilenler [32, 33, 37, 44].
## bounded-cca

qwen ile harfiyen farklı 12 yanıt [7, 22, 24, 26, 31, 32, 33, 37, 39, 44, 47, 59].

Q → G göreli ekleme normu, medyan 0.1965, en yüksek 0.2432.

G → Q göreli ekleme normu, medyan 0.2329, en yüksek 0.2571.

Uzun istemlerde ilk token ortalaması 19.988 sn.

Kısa istemlerde ilk token ortalaması 1.440 sn.

### İki yönü ayrı açıp kapatma

Kalibrasyon ve puanlama setlerinden ayrı üç istem için dört müdahale yapıldı. Aynı istem, aynı ağırlıklar ve aynı bölünmüş ön geçiş ile iki yön kapalı, yalnızca ileri, yalnızca geri ve iki yön açık koşulları karşılaştırıldı. Mesafe iki vektör farkının L2 normunun başlangıç vektörünün L2 normuna bölümüdür. Tam değerler intervention.jsonl dosyasında.

- Qwen → Gemma açılınca Gemma'nın 16. blok durumu %7,54–14,57 değişti.
- Dönüş kapalı iken ileri aktarımı açmak Qwen logitlerini üç örnekte de değiştirmedi.
- Tek başına Gemma → Qwen, kapalı duruma göre Qwen logitlerini %19,15–31,44 değiştirdi.
- Geri aktarım zaten açıkken ileri aktarımı da açmak Qwen logitlerini %3,78–5,15 değiştirdi.

Böylece iki yönlü hesap bağımlılığı görüldü. Logitler normalize edilmiş olasılıklar değildir. Bu yüzdeler doğruluk artışını veya yeni bilgi edinildiğini göstermez. Sınırlandırılmış CCA yüksek kazançlı ridge'e göre 6 ek doğru verdi, temel Qwen karşısında 4 kaybetti. Hem yöntem hem büyüklük değiştiğinden tek başına CCA'ya üstünlük atfedilemez.
