# İkinci deney serisi

## Dönüşümlü üretim

`alt-g` ilk token'ı Gemma'ya, `alt-q` Qwen'e verir. Bu modlar yalnızca iki yerel GGUF gerektirir. Kalibrasyon, gizli durum köprüsü, çıktı yeniden sıralama ve yanıt birleştirme kullanılmaz.

Her iki model de aynı soruyu kendi şablonuyla işler. Başlayan model bir token seçince parça ham bayt olarak diğer modelin tokenizer'ına özel token ayrıştırması kapalı biçimde aktarılır. Diğer tokenizer parçayı birden fazla girdiye ayırabilir. Bu girdilerle güncellenen model yalnızca bir yeni token seçer. Sırası yeniden gelen modelin bekleyen girdisi önce kendi son seçimi, sonra diğerinin ürettiği parçadır. Aynı metin her iki önbellekte farklı token dizileriyle temsil edilebilir. Geçmişin tamamı her adımda yeniden bölünmez. Üretilen parça farklı baytlara çözümlenirse aktarım başarısız sayılır.

İlk bitiş işareti iki tarafı da durdurur. Bazı kısa yanıtlarda ikinci model yalnızca bitiş kararı verir. Her JSONL kaydındaki trace dizisi sırasıyla konuşan model, yerel ID ve bayt sayısını içerir. Durdurma işareti görünür çıktıya girmez. İlk token zamanı başlatıcının ön işlemesini içerir. İkinci modelin ön işlemesi üretim süresine girer. Bu nedenle ilk token sonrası adım hızını yorumlarken toplam yanıt süresine de bakın.

## Köprü yöntemleri

Bu profillerde Gemma tek çıktı başlığıdır. Qwen, Gemma 10. blok → Qwen 10. blok → Qwen 16. blok → Gemma 16. blok yolunda ara hesap yapar. Qwen istemin en fazla son 192 UTF-8 baytını görür. Her ekleme ilgili katmanın kalibrasyon medyan normunun en fazla %10'u kadardır. İlk serideki ters yön ridge dosyası sınırın ölçeğini sağlar.

- **attention** 40 kalibrasyon durumunu sütun ortalamalarından arındırır. Sorgu ve anahtar kosinüs benzerlikleri 0,15 sıcaklıkla softmax'a girer. Ağırlıklar karşı modelin eşlenmiş, merkezlenmiş değerlerini birleştirir. Her iki yönde ayrı hesaplanır.
- **innovation** dönüş vektöründen Gemma'nın kendi 10. blok durumuyla tahmin edilen 16. blok güncellemesini çıkarır. Amaç iki modelde zaten ortak olan kısmın tekrar eklenmesini azaltmaktır. Kalan sinyalin yeni bilgi olması garanti edilmez.
- **consensus** aynı köprüyü çalıştırır. Tam soru iki tarafa da sığdığında (en fazla 192 bayt) ilk sekiz kararda ek bir oy kullanır. Gemma'nın ikinci adayı en iyi skora 1,8 logit mesafedeyse Qwen'in en iyi 32 adayının olasılıkları ilk bayta göre gruplanır. Gemma adayı için puan artışı 0,45 × ln(0,02 + bayt kütlesi) olur. Qwen önbelleği seçilen parçalarla ilerler. Bitiş işaretleri zorla eklenmez. Bu yaklaşık eşlemede aynı başlangıç baytını paylaşan farklı sözcükler ayırt edilemez. `changes` yerel argmax seçiminin kaç kez değiştiğini ölçer.

## Tekrarlama

[Kurulumdan](setup.md) sonra yerel ters yön kalibrasyonunu hazırlayın. Dönüşümlü testler bu adıma ihtiyaç duymaz.

```sh
target/release/medusa alt-g "Bir örnek ver."
target/release/medusa alt-q "Bir örnek ver."
target/release/medusa collect-reverse > .local/reverse-hidden.jsonl
.local/env/bin/python research/calibrate.py --reverse
target/release/medusa consensus "Bir örnek ver."
```

Önceki serilerde kullanılan görevler yeniden kullanılıyor. Yeni sonuçlar kör test sayılmaz.

## Sonradan seçilmiş iki soru

Gemma'nın daha önce çözüp ters yönlü ridge ile kaybettiği 6 ve 25 numaralı soruları ayrıca incelemek için `MEDUSA_PROBE=1` seçeneği kullanılır. Bu filtre yalnızca test satırlarını seçer, çıkarım kuralını değiştirmez. `reverse-control` iki yöne de sıfır ekler. `light` her iki haritanın ridge çıkışını 0,05 ile çarpar, sonra önceki medyan norm sınırını uygular. Bu iki sorudan toplam doğruluk tahmin edilemez.

`bash benchmarks/second.sh` ikinci seriyi yeni bir yerel klasörde bir kez çalıştırır. Önceden ölçülmüş Gemma, Qwen ve reverse yanıtlarıyla eşleştirir. İki GGUF, reverse-hidden.jsonl ve reverse-ridge.json hazır olmalıdır.
