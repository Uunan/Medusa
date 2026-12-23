# Medusa ölçümleri

Apple M1, 8 GiB, CPU, Q4_K_M. Her sistem ayrı süreçte çalıştı. Model yüklemesi hariç, ilk sorgu dahil. Süreler saniye. İlk token süresine şablon ve tokenizasyon dahil. Üretim hızı ilk token sonrası adımların toplam süreye bölümü, varsa durdurma adımı dahil. RSS süreç tepe değeridir, Metal bellek tahsisini ayrı ölçmez.

|Sistem|Doğru|Başarı|İlk token ort.|Token/sn|Yanıt ort.|RSS MiB|Çıkarım hatası|Sınıra ulaştı|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|gemma|32/60|53.3%|2.798|14.55|3.295|3633|0.0%|2|
|qwen|27/60|45.0%|2.104|19.95|2.286|2658|0.0%|1|
|medusa|17/60|28.3%|3.466|22.00|3.579|4401|0.0%|0|

|Alan (6 soru)|gemma|qwen|medusa|
|---|---:|---:|---:|
|knowledge|4|3|2|
|logic|4|3|3|
|math|1|2|2|
|tr|5|3|1|
|en|5|4|1|
|code|4|4|1|
|debug|2|3|2|
|algorithm|1|1|1|
|long|6|4|4|
|multi|0|0|0|

Her soru eşit ağırlıklı. Açgözlü seçim, 20 token sınırı, Qwen düşünme modu kapalı. Kod, hata ayıklama ve algoritma puanları 416 pozitif girdi çifti üzerinde tamsayı ifadesi eşdeğerliğini ölçer. Diğer yanıtlar kısa referanslarla karşılaştırılır. Uzun bağlam testi 140 kayıt içinde anahtar arar. Bu testler kapsamlı yazılım üretimini, serbest anlatımı veya tam bağlam sınırını ölçmez. Öznel puan verilmedi.

## medusa

İki temel modelin de kaçırdığı yeni doğrular []. Qwen karşısında kazanılanlar [], kaybedilenler [0, 20, 22, 24, 25, 28, 30, 31, 33, 37].
## medusa

Qwen ile harfiyen farklı 41 yanıt [0, 2, 3, 4, 5, 6, 8, 10, 13, 16, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 39, 41, 44, 45, 47, 49, 54, 56, 57, 58, 59].

Q → G göreli ekleme normu, medyan 0.7614, en yüksek 1.2132.

G → Q göreli ekleme normu, medyan 1.0402, en yüksek 1.5846.

Uzun istemlerde ilk token ortalaması 21.703 sn.

Kısa istemlerde ilk token ortalaması 1.439 sn.

### Yorum

İki kat ridge kazancı Qwen'in 10 doğrusunu kaybettirdi. Geri dönüş güncellemesinin medyan normu alıcının kendi normunu geçti. Güncellemenin artık akışını aşırı değiştirmesi olası bir açıklama. Kayıpların nedenini tek başına norm ölçümü kanıtlamaz. 22 adım/sn görülse de kısa yanıtlar ve örnek başına sabit maliyet bu sayıyı etkiliyor. Yanıt süresi Qwen'den uzun. Bazı derlemeler arka planda yapıldığından zamanlar tek koşunun yaklaşık değerleridir.

### Token hizası

40 kalibrasyon ve 2 ek UTF-8 metni iki tokenizer ile çözüldüğünde 42 metnin tamamı bayt düzeyinde yeniden kuruldu. Geçerli karakter sonlarında Gemma 339, Qwen 346 parça sonu verdi, 331 sınır ortak çıktı. 12 metinde sınırlar farklıydı. Tek tek token ID'leri aktarılmadı. Sınır listeleri alignment.jsonl dosyasında. Çıkarımda son şablon konumları kullanıldı.
