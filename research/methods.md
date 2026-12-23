# Farklı omurgalar arasında aktarım

Burada bilgi paylaşımı için üç kanıt düzeyi ayırıyoruz. Bir tensörün diğer hesap grafiğini değiştirmesi mekanik iletişimi, doğru yanıt sayısının artması görev faydasını, eşleştirmesi bozulmuş kontrole ve bağımsız yeni sorulara karşı üstünlük ise içeriğe bağlı genellemeyi destekler. Tek başına değişen çıktı bilgi kazanımını kanıtlamaz.

|Yöntem|Mimari ve tokenizer|Dense / MoE|Parametre ve eğitim|Hız ve aktarım|
|---|---|---|---|---|
|[BLaMMoE](https://github.com/dev-boz/BLaMMoE)|Farklı uzman uzayları ve tokenizer'lar|Uzman çıkışı gerektirir, burada ancak blok çıkışına uyarlanabilir|Donmuş kaynaklar, köprü ayrıca kurulmalı|Çift ileri geçiş ve uzman iletişimi. Proje deneysel|
|[MergeME](https://arxiv.org/abs/2502.00997)|Heterojen ağ seçeneği var, sözcük eşliği ayrıca çözülmeli|Uzmanlardan MoE kurar|Yeni düzen ve yönlendirici, varyanta göre ince ayar|Seyrek seçim hesap azaltabilir, yönlendirme tek başına karşılıklı aktarım göstermez|
|[Mixture of Thoughts](https://arxiv.org/abs/2509.21164)|Farklı modeller, ortak gizli uzay, farklı dizi uzunluklarına dikkat uygulanabilir|Model düzeyi uzmanlar, dense de olabilir|Donmuş omurga, eğitilen yönlendirici ve çapraz dikkat|Seçilen modeller ve etkileşim katmanları ek maliyet getirir, doğrudan temsil aktarır|
|[Cool-Fusion](https://arxiv.org/abs/2407.19807)|Farklı tokenizer ve mimari|Her ikisi|Eğitimsiz, donmuş|Aday dizileri puanlar, iç durum paylaşımı yok|
|Ağırlık ortalaması ve [MergeKit](https://github.com/arcee-ai/mergekit)|Doğrudan ortalama eş biçimli ve hizalı ağırlık ister, sözlük eşleme yetmez|Uyumlu dense veya MoE|Yeni ağırlıklar, eğitimsiz seçenekler var|Tek model maliyeti, bu iki FFN boyutu ve dikkat türü uyuşmuyor|
|Upcycling ve uzman nakli|Giriş ve çıkış projeksiyonu gerekir, token sınırları bağımsız|Dense FFN kopyalarından MoE yapılabilir|Yeni uzman düzeni ve genellikle öğrenilmiş kapı|Seçici hesap mümkün, bu çiftte hazır uzman yok|
|[Procrustes](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key), ridge, düzenlenmiş CCA|Ortak metin konumları, farklı genişlik ve tokenizer|Her ikisi|Donmuş modeller, eşlenmiş kalibrasyon örnekleriyle kapalı form|Düşük ranklı çarpım ucuz, kaynak modelin ön işlemesi pahalı. İçerik aktarımı deneyle sınanmalı|

[Candle](https://github.com/huggingface/candle) Rust tensör işlemlerini, [mistral.rs](https://github.com/EricLBuehler/mistral.rs) hazır çok mimarili çıkarımı sunuyor. Bu deneyde [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/868803eb50d0c014f8c68a6ab94a877e90920416) seçildi. Aynı sürümde iki metin grafiği de l_out düğümlerini adlandırıyor ve ggml değerlendirme geri çağrısı sunuyor. Diğer arka uçlara karşı hız kıyası yapılmadı.

İki yerel tokenizer BPE kullanıyor. Gemma boşluğu önceki parçayla birleştiren Split, Qwen sayı ve harfleri ayıran regex dizisi kullanıyor. Farklı embedding genişlikleri ve sözcük sayıları nedeniyle eş ID veya doğrudan KV kopyası anlamlı değil. Aynı UTF-8 kullanıcı metnini iki yerel sohbet şablonuyla işlemek, bağımsız tokenizer'larda ortak bir anlam sınırı sağlar. Görsel dal bu çalışmanın dışında.
