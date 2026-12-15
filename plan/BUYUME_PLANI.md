# JIFRAF-12B: Kendini Genişleten Model (12B'den 120B+'ya sürüm güncellemesi gibi)

Tarih: 2026-11-14. Durum: Faz A KODLANDI ve test edildi (2026-11-14, Patron onayı). Eğitim değişmedi.

## 1. Fikir

Modeli "ev" gibi kuruyoruz: 12B bugünkü yapı, ileride yeni oda (uzman, katman, genişlik) eklenerek 24B, 48B, 120B+ olur. Yeni bir dil modeli sıfırdan eğitilmez, eski ağırlıklar korunur, genişleme bir sürüm güncellemesi gibi yapılır. Tokenizer, API ve karar/ahlak başlığı sürümler arasında aynı kalır.

## 2. Hangi eksenlerde büyür (yayınlanmış yöntemlere dayanır, bizde doğrulanmadı)

| Eksen | Nasıl | İşlevi koruma yolu | Maliyet |
| --- | --- | --- | --- |
| Uzman sayısı (64 → 128 → 256) | Mevcut uzmanı kopyala ve böl, router'a yeni satırlar ekle | Yeni uzmanlar kopya başlar, router yeni satıra küçük yanlılıkla başlar (sparse upcycling, expert splitting) | En ucuz: parametre çok artar, aktif parametre ve hız sabit |
| Katman sayısı (24 → 32 → 48) | Araya özdeşlik katmanı ekle (çıkış projeksiyonu sıfır) | Sıfır başlatılan artık bağlantı, ilk anda çıktı değişmez (block expansion) | Orta |
| Genişlik (d_model, FFN) | Boyut ekle, yeni satır ve sütunlar sıfır | Net2Net tarzı işlev koruyan genişletme | En pahalı, dikkat başı sayısı ve KV de değişir |
| Bağlam uzunluğu | RoPE ölçekleme, kısa devam eğitimi | Aynı ağırlıklar | Ucuz |

Önerilen sıra: önce uzman sayısı (12B → ~24B → ~48B → 120B+ toplam, aktif parametre ~2B civarı kalır), sonra katman, genişlik en sonda. Böylece 120B+ toplam parametreli ama hızı 12B gibi bir model hedeflenir.

## 3. Bugünden alınması gereken kararlar (temel atılırken)

1. **Manifest tabanlı yapı.** `model_manifest.json`: sürüm, katman listesi, uzman sayısı, genişlik, tokenizer kimliği, kontrol noktası şeması, uyumluluk sürümü. Model kodu sabit sayı değil manifestten okur (bugünkü `presets` zaten buna yakın).
2. **Uzman başına parça (shard) kaydı.** Her uzman ayrı dosya ya da ayrı tensör grubu: yeni oda eklemek eski dosyaları yeniden yazmaz, bellek sayfalama ile de uyumlu.
3. **Router'ı genişlemeye hazır tut.** Router ağırlığı `[uzman, d_model]` şeklinde, uzman eklemek satır eklemektir. Yük dengesi kaybı ve yerellik kaybı uzman sayısından bağımsız tanımlı olmalı.
4. **Tokenizer ve vocab sabit.** 96.256 vocab ayrılmış alanlarla donduruldu, sürümler arası değişmez. **Düzeltme (15 Ara 2026):** Qwen tohumuna geçişle sözlük Qwen'in **151.936**'lık sözlüğü oldu (2B faz 2 ile aynı); kendi 96.256'lık sözlüğümüz bırakıldı. Kural aynı: sözlük sürümler arası değişmez.
5. **Sürüm uyumluluk testi.** Her genişleme için "ilk adımda kayıp eskisinden en fazla X kötü" testi (işlev koruma kanıtı), sonra devam eğitimi.
6. **Yetenek/değer başlıkları ayrı modül.** Karar başlığı ve ahlak katmanı genişlemeden etkilenmez, ayrı sürümlenir.
7. **Büyüme ölçütü.** Ne zaman büyürüz: doğrulama kaybı doygunluğa ulaşınca ve kapasite testlerinde (uzman kullanım dağılımı, ölü uzman oranı) yeni uzmana ihtiyaç görününce. Eşik değerleri bizim ölçümlerimizle belirlenir.

## 4. Dürüst sınırlar

- İşlev koruyan genişletme başlangıç noktasını korur, ama yeni kapasitenin değer üretmesi için yine büyük devam eğitimi gerekir. "Sürüm güncellemesi" eğitimsiz değildir, sıfırdan eğitimden çok daha ucuzdur.
- 120B+ parametre depolama ve ağ maliyeti getirir. Düşük bellek hedefi için 2-bit uzman ve sayfalama (Faz 2a bulguları) şarttır (15 Ara: 2 bit 2B ölçümünde elendi; tarif 3 bit + A8 + Hadamard-128, BELLEK_PLANI bölüm 27, yani büyümede sayfalamanın payı artar); yerellik henüz kendiliğinden oluşmuyor.
- Katman ve genişlik büyütme, dikkat/KV bellek tarafını da artırır, bu yüzden uzman ekseni önceliklidir.
- Sayılar (24B, 48B, 120B) hedeftir, ölçülmüş değildir.

## 5. Fazlar

- Faz A (TAMAM): `jifraf12b/grow.py`: `model_manifest.json`, uzman başına kayıt (`save_sharded`/`load_sharded`), `expand_experts` (işlev koruyan uzman ekleme, çıktı birebir aynı). `tests/test_grow.py` 6/6 geçti. Router zaten `[uzman, d_model]` biçiminde, değişiklik gerekmedi.
- Faz B (TAMAM, 2026-11-14, proto_cpu 40M, 32 → 64 uzman, 300 adım devam eğitimi, `experiments/faz_b_buyume.py`, sonuç `runs/faz_b/faz_b_sonuc.json`): büyütme anında val kaybı birebir aynı (3,5594 → 3,5594). Yeni uzmanlar devreye girdi (trafiğin %51'i). 300 adım sonunda büyütülmüş 3,607, kontrol 3,586 (+0,02 kötü). Sonuç: mekanizma çalışıyor, ama kopya uzmanlar başta fazlalık olduğu için kısa vadede küçük bir maliyet var; kazanç ancak uzun devam eğitimiyle (GPU'da, binlerce adım) ölçülebilir, henüz kanıtlanmadı. Ders: yeni uzman bias'ı eski bias'ların en küçüğünün altından başlamalı ve kaynak uzmanın bias'ına doğru yükseltilmeli (ilk denemede yeni uzmanlar hiç seçilmemişti).
- Faz C (500M): katman genişletme ve router yük dengesi kanıtı.
- Faz D (12B → 24B): ilk gerçek "sürüm güncellemesi".

## 6. Aynı fikir JIFRAF yazılım tarafında

Bu, JIFRAF'taki "Adaptive Module Housing" kavramının (modül dolunca alt oda açan `_manifest.json`) model karşılığıdır: yazılım klasörleri odalarla, model uzmanlarla büyür. Ortak ilke: tek giriş kapısı, manifest, eskiyi bozmadan ekleme.
