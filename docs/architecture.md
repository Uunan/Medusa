# Çıkarım akışı

1. Model kaydı yerel config ve safetensors boyutlarını karşılaştırır. Bugünkü çalışma profilleri Gemma2ForCausalLM ve Qwen3_5ForConditionalGeneration ile sınırlı. Farklı bir model çifti için şablon, boyut, GGUF grafiği ve katman adları tekrar doğrulanmalı.
2. Qwen kendi sohbet şablonunun son token'ına kadar ilerler. CPU grafiğinde sıfırdan sayılan 10. bloğun son satırı okunur. Bu satır kullanıcı sorusunu görmüştür. Ayrı bir yanıta örnekleme yapılmaz.
3. Rust merkezlenmiş 2048 boyutlu durumu en fazla 39 bileşene indirir ve 2304 boyutlu Gemma güncellemesini hesaplar. Gemma kendi şablonunda sorunun en fazla son 192 UTF-8 baytını görür. 10. blok son satırına eklenen güncelleme 16. bloktan okunur.
4. İkinci harita 2304 boyutlu Gemma durumunu Qwen'in 2048 boyutuna taşır. Qwen sakladığı bağlamı ve son şablon token'ını kullanırken 16. blokta bu güncellemeyi alır. Sonraki bloklar, logitler ve önbellek etkilenebilir.
5. Sonraki token'lar sadece Qwen ile üretilir. Örnekler arasında bellek sıfırlanır. Ek Gemma çağrısı veya ayrı cevap birleştirme yoktur. Çıktı tek dil modeli başlığından gelir.

Bu planlama iki yönde aynı soruya bağlı çalışır. Bağımsız düğüm olmadığı için iki tam önişleme paralelleştirilmedi. Tek ön geçiş ve 512 token mikrogruplar kullanıldı. Gecikme ve belleği daha da düşürmek için Gemma'nın 16. blok sonrası kısmını hesap grafiğinden çıkarmak denenebilir. Mevcut sürüm bu kısmı da hesaplar. Token bazında karışım, öğrenilmiş dikkat ve model ağırlıklarına müdahale yoktur.

## Haritalar

Her yön için X kaynak ve Y hedef olmak üzere sütun ortalamaları çıkarılır. İnce SVD ile örnek altuzayında hesap yapılır. Ridge cezası ortalama kare tekil değerin 0,2 katıdır. Ölçekli ortogonal Procrustes yalnızca gözlenen altuzayda uygulanır. Düzenlenmiş CCA beyazlatılmış çapraz kovaryansın 12 baskın yönünü kullanır. Yalnızca tahmin edilen fark eklenir. Kalibrasyon sırasında iki yön de müdahalesiz durumları görür. Çalışırken ikinci harita ilk müdahaleyi taşıyan durumu gördüğünden dağılım kayabilir.

Her kayıttaki relative_delta iki yöndeki eklemenin L2 normunun alıcının önceki normuna oranıdır. Sıfırdan farklı oran bir güncellemeyi gösterir. Faydayı değerlendirmek için yanlış eşlenmiş kontrol ve daha büyük kör test gereklidir.

## Ters yön

`collect-reverse` aynı örnekleri kullanır, bu kez ilk ve son aşamada Gemma, ortada Qwen çalışır. Dolayısıyla iki haritanın katman uçları ve istatistikleri değişir. `research/calibrate.py --reverse` ayrı bir harita takımı yazar. `reverse` her iki yönde medyan hedef normunun %20'siyle sınırlı ridge kullanır. Dizilerde ilk oran Gemma → Qwen, ikinci oran Qwen → Gemma'dır. Sonraki token'ları yalnızca Gemma üretir. Bu deney çıktı omurgası ve dönüşüm seçimini birlikte değiştirdiği için farkı tek etkene bağlamak mümkün değildir.
