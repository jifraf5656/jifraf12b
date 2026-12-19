# JIFRAF-12B yol haritası ve takvimi

Tarih: 21 Kasım 2026 (ilk sürüm 15 Kasım, önceki 18 Kasım). Kaynaklar: README, BELLEK_PLANI (bölüm 6-17), raporlar/ (bağımsız val, kararlılık, yenilik taraması), BUYUME_PLANI, VIZYON_FIKIRLERI, BAGLAM_FABLE, prototip_inceleme/KARAR_*.md, proje hafızası.
**Düzeltme (15 Ara 2026):** bölüm 5'in bütçesi TPU v5e ve 300 $ ile yeniden hesaplandı; 12B rakamları 2B kararlarıyla uyumlu hale getirildi (Qwen tohumu, Qwen sözlüğü 151.936, 3 bit + A8 + Hadamard-128, 2 bit elendi). Değişen satırlarda "15 Ara" notu var; geri kalan bölümler 21 Kasım'daki durumu anlatır.
Grafikler: `yol_haritasi/takvim_gantt.png`, `yol_haritasi/ilerleme.png`, `yol_haritasi/hesaplama_ihtiyaci.png` (ilk ikisi `yol_haritasi/grafikler.py` ile üretilir).

Bu belge bir öneridir. Tarihler ve yüzdeler tahmindir; karar Patron'undur. Bu sürüm başlamadan önce bağımsız uzmana (üçüncü göz, Opus 5.5; Fable kredisi bitmişti) danışıldı; yüzdeler onun itirazıyla aşağı çekildi, "kanıt düzeyi" sütunu ve K1 kapısının iki parçaya bölünmesi onun önerisi.

---

## 1. Tek bakışta durum

- **Neredeyiz:** Faz 2a'nın (80M prototip) kapanışındayız. Muon ve WSD GPU'da doğrulandı; yerellik ölçüldü. K1 yapılandırması belli: **Muon + WSD, yerellik kapalı**. K1 koşusu 17 Kas'ta bitti: uzman 3 bit 3,523, 2 bit 3,591 (+0,068); öneri ölçütü (+0,03) **3 biti** gösteriyor, karar 8 Aralık'ta Patron'un (BELLEK_PLANI bölüm 15).
- **Şu an sürüyor (21 Kas):** K1b BitNet koşusu Kaggle'da: uzmanlar üçlü 1.58 (absmean) ve 1.58 + int8 aktivasyon. Sonuç ~13:00 ve ~15:00 İstanbul saati. Soru: uzmanlar 2 bitlik pakette kalabilir mi (12B ~3,6 GiB), yoksa 3 bite mi geçilir (~4,4 GiB)?
- **Yeni ve önemli bulgu (19 Kas):** tek tohumlu deneylerde gürültü sanılandan büyük. CPU'da tohum yayılımı eski val'de 0,01-0,02, bağımsız Türkçe sette ~0,08. Yani 0,02-0,03'lük eşiklerimiz tek koşuda gürültü düzeyinde; bundan sonra kol karşılaştırmaları bağımsız sette, eşleştirilmiş ve mümkünse ≥2 tohumla yapılmalı.
- **12B'ye giden yolun yaklaşık %18'i tamam.** Kod ve tasarım tarafı neredeyse bitti; ölçek (veri + hesaplama) tarafı daha başlamadı.
- **Asıl darboğaz kod değil, hesaplama kaynağı.** Ücretsiz Kaggle ile 500M ablasyonu yapılabilir, 2B pilot ve 12B yapılamaz (bkz. bölüm 5). Elde edilen dış kaynak hâlâ **0**; TRC bekleniyor, Tech Istanbul gönderildi (20 Kas), Herkes İçin GPU dosyası hazır.
- **Hedef tarih (kredi gelirse):** 12B v1 Aralık 2027. Kredi gelmezse 500M'den sonrası belirsiz. (15 Ara: 12B artık Qwen tohumundan devralma + damıtma + 15-20B token devam eğitimi; Kaggle + 300 $ ile hesap yetiyor, engel eğitim belleği. Bölüm 5.)

---

## 2. Ne yaptık (6-21 Kasım 2026)

Kanıt düzeyi: **T** = tek tohum, **2T** = ≥2 tohum, **B** = bağımsız sette ölçüldü, **Ö** = ölçüt önceden yazıldı.

| Tarih | Ne yapıldı | Sonuç | Kanıt |
|---|---|---|---|
| 6 Kas | Faz 0: mimari + kod tabanı | 12,13B toplam / 1,96B aktif; 5 doğruluk testi geçti | Test |
| 6 Kas | Faz 1: veri hattı + tokenizer kodu | Temizleme, PII, dedup, 1T karışım, Unigram tokenizer; 13/13 test | Test |
| 7-10 Kas | Faz 1-mini (bulut CPU, 40M model, 49M token) | Val kaybı 3,44, isabet %44 | T |
| 12-14 Kas | Kaggle sürüm 4-5 (80M, 16.000 adım) | Taban 3,697 / 2-bit uzman 3,753 (+0,056, eşik +0,03 hafif aşıldı); selfspec 1,45-1,68x | T, Ö |
| 14 Kas | Büyüme Faz A + B | Uzman ekleme işlevi birebir koruyor; 32→64 uzman bozmuyor, kısa vadede kazanç yok (+0,02) | T |
| 14-15 Kas | Uzman sayfalama | Paket ~15 kat küçük (2,17 bit/ağırlık), kayıp aynı; önbellek int8 ile 4 kat küçük | Ölçüm |
| 15 Kas | Vizyon ablasyonu (CPU, 1000 adım, tek tohum) | **Muon 5,021 vs AdamW 5,307**; Muon+WSD **4,913**; MTP fayda yok; kaliteli veriyle soğutma kanıtsız | T (CPU) |
| 14 Kas | Google TRC formu gönderildi | Cevap yalnız yer açılırsa gelir | - |
| 15 Kas | Deney I (yerellik, Kaggle, 3000 adım) | Yerellik çalışıyor ama pahalı: 0,05 ile uzman oranı %35 → %25, kayıp +0,084 | T |
| 16 Kas | **Kaggle uzun doğrulama** (6000 adım, 2xT4) | **AdamW 4,061 / Muon 3,834 / Muon+WSD 3,804**; Muon T4'te yalnız ~%2 yavaş | T |
| 16 Kas | Yerellik taraması (Muon+WSD üstünde, artan takvim) | 0,02: 3,803 (etkisiz) / 0,05: 3,832, uzman %30 / 0,1: 3,839, uzman %28 | T |
| 16 Kas | Edge0 incelemesi (BELLEK_PLANI bölüm 14) | Bize uyan 6 fikir (E1-E6); en ucuzu E1 önbelleğe göre yönlendirme | İnceleme |
| 16 Kas | **K1 kararı** ve K1 koşusu hazırlığı | Muon + WSD, yerellik kapalı; `configs/k1.json`, `scripts/kaggle_k1.py`, Kaggle defteri CPU'da uçtan uca denendi | - |
| 17 Kas | **K1 koşusu** (Kaggle 2xT4, 16.000 adım) | Uzman **3 bit 3,523 / 2 bit 3,591** (+0,068); eğri boyunca fark 0,045-0,068 | T, Ö |
| 17-18 Kas | Hız A/B ve E2(b) (Kaggle) | Gruplu uzman çekirdeği T4'te **1,78x**; önden yönlendirme eğitimde +0,023 (ölçüt +0,02 sınırında) | T, Ö |
| 18 Kas | BitNet incelemesi (CPU, 800 adım) | Absmean üçlü (1.58) 3 bit farkını **+0,019 → +0,009**'a indirdi; int8 aktivasyon bedava; C çekirdeği 1 tokenda **1,76x**, 16x az bellek | T (CPU) |
| 19 Kas | **Bağımsız doğrulama seti** + CPU A/A | Sabit TR/EN set (`faz1mini/val_bagimsiz`); tohum yayılımı bağımsız TR'de ~0,08 | 3 tohum |
| 19 Kas | Birebir devam + kararlılık sigortaları | Kesilen koşu kesintisizle bit düzeyinde aynı; sigortalar kapalı, 42/42 test | Test |
| 19 Kas | AirLLM + LoRA incelemesi, L1 deneyi | AirLLM bize yeni şey katmıyor; LoRA alanda tam ayarın ~%25'i, unutma ~0 | T (CPU) |
| 19-20 Kas | Kredi: Herkes İçin GPU dosyası, hibe taraması, Tech Istanbul | Dosya hazır; **Tech Istanbul Ön Kuluçka formu 20 Kas'ta gönderildi**; Prime Intellect/Lambda taslakları Patron onayında | - |
| 20-21 Kas | Yenilik taraması (Hyperball, momentum ısınması, sıfır başlatma, geç QAT, grup-128 ölçek) | Hepsi kodda, varsayılan kapalı. CPU ön okuma: biri zararlı (hb06 +0,06), diğerleri nötr; **benimsenen yok** (ayrıntı aşağıda) | T (CPU), Ö |
| 21 Kas | **K1b BitNet koşusu** (Kaggle, sürüyor) | 1.58 kolu ~13:00, 1.58+A8 kolu ~15:00 İstanbul | T, Ö |

### Yenilik taraması CPU ön okuması (21 Kas, 40M, 800 adım, tek tohum)

Resmi rapor yenilik başlığında yazılacak; burada yalnız ham val kayıpları. Önceden yazılan ölçüt: Δ ≤ −0,03 ve aa s0-s2'nin (4,573 / 4,583 / 4,594) hepsinden iyi = umut verici; Δ ≥ +0,02 zararlı; arası nötr.

| Kol | Val 799 | Taban | Okuma |
|---|---|---|---|
| Hyperball, lr 6e-4 (hb06) | 4,633 | 4,573 | zararlı (+0,06) |
| Hyperball, lr 1,2e-3 (hb12) | 4,556 | 4,573 | nötr (−0,017) |
| Momentum ısınması (mw) | 4,562 | 4,573 | nötr |
| Çıkışları sıfır başlatma (zi) | 4,577 | 4,573 | nötr |
| 1.58 geç QAT 0,6 (q158gec) | 5,040 | 5,046 (q158) | nötr |
| 1.58 grup-128 ölçek (q158g128) | 5,048 | 5,046 (q158) | nötr |

Açık kalan: geç QAT'ın asıl ölçümü Kaggle'da yapılacaktı; K1b'nin ikinci kolu A8 oldu, **geç QAT Kaggle'da ölçülmedi**.

### 16 Kasım sonuçları (80M, 6000 adım, tek tohum)

| Kol | Val kaybı | Fark (Muon+WSD'ye) | %90 trafik için uzman oranı (ort.) |
|---|---|---|---|
| AdamW (kosinüs) | 4,061 | +0,257 | ~%35 |
| Muon (kosinüs) | 3,834 | +0,030 | ~%35 |
| **Muon + WSD** | **3,804** | - | %35,0 |
| + yerellik 0,02 (artan) | 3,803 | -0,001 | %34,3 |
| + yerellik 0,05 (artan) | 3,832 | +0,028 | %30,3 |
| + yerellik 0,1 (artan) | 3,839 | +0,035 | %27,8 |

Okuma: Muon GPU'da da net kazanıyor (-0,227) ve neredeyse bedava; WSD ek -0,03 veriyor. Yerellik gerçek ama zayıf: uzman oranını %35'ten %28-30'a indirmek +0,03 kayba mal oluyor (hedef ≤ +0,02). 12B'nin 2 bitlik uzman havuzu (~2,9 GB) 8 GB RAM'e zaten sığdığı için (Edge0 analizi, bölüm 14) yerelliği eğitime koymadan kapalı bırakmak makul; çıkarım anında önbelleğe göre yönlendirme (E1) eğitimsiz bir alternatif olarak denenecek. Yerellik kayıtları (0,05 sonuçları) 500M'de yeniden açılabilir. Ayrıntı: BELLEK_PLANI bölüm 12-14.

---

## 3. İş kalemleri: yüzde kaç tamam

![İlerleme](yol_haritasi/ilerleme.png)

| İş kalemi | Tamam (18 Kas → 21 Kas) | Kalan en önemli iş |
|---|---|---|
| Mimari tasarım + kod tabanı | %95 | Uzman dağıtımı hâlâ Python döngüsü (GPU'da yavaş) |
| Veri hattı + tokenizer kodu | %90 | ~~96K tokenizer'ı büyük korpusta eğitmek~~ (15 Ara: gerek kalmadı, Qwen sözlüğü 151.936 kullanılıyor) |
| 80M prototip deneyleri (Faz 2a) | %95 → **%96** | ~~K1 koşusu~~ (bitti), K1b sonucu (bugün), kapanış raporu |
| Vizyon ablasyonları + yenilik taraması | %85 → **%87** | Yenilik adayları CPU'da nötr; geç QAT Kaggle'da ölçülmedi; ikinci tohum yok |
| Büyüme mekanizması (Faz A-D) | %45 | Faz C (500M'de katman büyütme), Faz D (12B→24B) |
| Düşük bellek çalışma zamanı | %40 → **%45** | i2 C çekirdeği var (1 tokenda 1,76x) ama ön doldurmada yavaş; SIMD, grup ölçeği paketleme, GGUF |
| Hesaplama kaynağı / kredi | %15 → **%20** | Elde edilen: **0**. TRC ve Tech Istanbul cevabı; Şubat'ta Herkes İçin GPU |
| Değerlendirme altyapısı (yeni satır) | **%40** | Bağımsız TR/EN set hazır; K1/E2b/K1b kontrol noktalarını bu sette ölçmek, Kaggle'da A/A |
| Karar başlığı + kalibrasyon | %15 | Yalnız sentetik veride denendi; VALUE tipi yok; gerçek etiketli veri yok |
| Gerçek ölçekte veri | %5 | 74M token var, hedef 1T; tr_academic ve diyalog toplayıcısı yazılmadı |
| 500M ablasyon | %0 | Ocak 2027'de başlar; **önce lr taraması** (aşağıda) |
| 2B pilot | %0 | Kredi gerekir |
| 12B ana eğitim + hizalama | %0 | Kredi gerekir |

---

## 4. Takvim

![Takvim](yol_haritasi/takvim_gantt.png)

### Kilometre taşları ve karar kapıları

| Tarih | Kilometre taşı | Geçme ölçütü |
|---|---|---|
| ~~15 Kas 2026~~ | Deney I sonucu | **Bitti:** yerellik çalışıyor, sabit katsayıda pahalı |
| ~~16 Kas~~ | Kaggle uzun doğrulama + yerellik taraması | **Bitti:** Muon -0,227, WSD -0,03; yerellik +0,03 bedelle %30 |
| 17 Kas (bitti) | ~~**K1 koşusu**~~ (Kaggle 2xT4, 7,8 saat). Sonuç: 3 bit 3,523, 2 bit 3,591, fark +0,068: Muon+WSD, yerellik kapalı, uzman 2 bit / 3 bit, 16.000 adım | Öneri ölçütü: 2 bit kaybı 3 bitin en çok +0,03 üstündeyse 2 bit kalır; değilse 3 bit (toplam bellek hedefi ~4,4 GiB'e çıkar) |
| 21 Kas (sürüyor) | **K1b BitNet koşusu** (1.58 ve 1.58+A8) | Uzman biti seçeneğini 3 bite karşı sınar (aşağıdaki K1 kapısı) |
| **8 Ara 2026 — K1** | Faz 2a kararı, iki parça | **(a) Donan:** Muon, WSD, yerellik kapalı (kanıt büyük, −0,227). **(b) Uzman biti = geri dönülebilir varsayılan:** 1.58'in 3 bite farkı ≤ +0,01 → 1.58 (2 bit paket); +0,01 ile +0,03 arası gri bölge → bağımsız sette eşli bpb ölçümü, yine belirsizse bellek önceliğine göre Patron seçer; > +0,03 → 3 bit. Not: K1b kendi verisini/tokenizer'ını üretiyorsa 3,523 ile doğrudan kıyas geçersiz, kıyas bağımsız sette bpb ile yapılır. 500M'de iki bit seçeneği iki tohumla yeniden ölçülür |
| Ara-Oca | Uzman çekirdeği + TPU taşıma hazırlığı | T4'te tok/s ölçülür; TRC kabul ederse hemen TPU'ya geçilebilir |
| 15 Oca 2027 | ~~96K tokenizer~~ Qwen sözlüğü (151.936; 15 Ara) + 5-10B token gerçek korpus | Qwen sözlüğünün Türkçe token/kelime ve morfem uyumu raporu |
| Kasım-Aralık 2026 | Tech Istanbul Ön Kuluçka sonucu (gönderildi 20 Kas) | E-postayla gelir |
| ~1 Şub 2027 | Herkes İçin GPU çağrısı (tahmini) | Başvuru dosyası hazır olmalı (80M + 500M ilk sonuçlar) |
| Oca 2027 (500M ilk iş) | **lr taraması** (21 Kas, Patron onayı) | 3 değer {6e-4, 1,2e-3, 2,4e-3}, kısa koşu (~%10 bütçe), Muon matrisleri ile AdamW grupları (gömme, router) ayrı ele alınır; merkez 6e-4'te kalır (K1c: 1,2e-3 kazandırmadı). Kazanan lr bütün 500M kollarında ortak |
| **31 Mar 2027 — K2** | 500M ablasyon kararı | GQA / MLA / Mamba2 karması arasından kazanan; katman büyütme kanıtı |
| **30 Haz 2027 — K3** | 2B pilot kapısı | MoE dense'i geçiyor mu, taslak kabulü ≥%50, Türkçe ölçütlerde ilerleme |
| Tem-Eyl 2027 | 12B ana eğitim | Krediye bağlı |
| **Ara 2027** | **12B v1** | Uzman 3 bit + A8 + Hadamard-128 (QAT/GPTQ; 4 bit PTQ yedek, 15 Ara), GGUF, 8 GB'ta çalışma (~4,6 GiB ağırlık), tam değerlendirme |

### Paralel giden işler

Aynı anda üç hat yürür, birbirini beklemez:

1. **Deney hattı (Kaggle/Colab):** ~~Deney I → uzun doğrulama → yerellik taraması → K1 koşusu~~ → ~~hız A/B + E2(b)~~ → ~~K1b~~ → ~~K1c~~ (21-22 Kas bitti, BELLEK_PLANI 16d: lr 1,2e-3 kazandırmadı, üçlü geç QAT 3 bit lr12 ile başa baş; bağımsız set bpb bekliyor) → Faz 2a kapanışı → 500M ablasyon.
2. **Altyapı hattı (bulut CPU + kod):** Edge0 E1 (önbelleğe göre yönlendirme, ayrı başlıkta yürüyor) ve E2(a), uzman çekirdeği, PyTorch/XLA taşıma, 2-bit C çekirdek, GGUF. GPU kotası harcamaz.
3. **Veri hattı (Kaggle'ın internetli makinesi):** ~~96K tokenizer~~ Qwen sözlüğü (151.936), 5-10B token korpus, sonra 12B devam eğitimi için 15-20B token (15 Ara: 1T hedefi bütçeyle uyumsuz, bölüm 5).
4. **Kredi hattı (arka planda):** TRC bekleniyor (günlük e-posta kontrolü), Tech Istanbul gönderildi, Şubat'ta Herkes İçin GPU başvurusu; Prime Intellect/Lambda taslakları Patron onayında.
5. **Değerlendirme hattı (19 Kas'tan beri):** bağımsız TR/EN set; kol karşılaştırmaları eşleştirilmiş, bpb ve mümkünse ≥2 tohumla.
6. **Damıtma hattı (24 Kas, "3. yol"):** açık lisanslı öğretmenden metin düzeyi damıtma; D1 (80M, ham vs öğretmen yeniden yazımı, 2 kol × 2 tohum) Kaggle'da iki oturum. Plan ve D0-D6 sırası: `raporlar/damitma_plan.md`.

Kural: bir hattın sonucu yalnız karar kapısında (K1, K2, K3) diğerine girer.

### Beceri dosyası izleme (SFT eklentisi, 18 Kas'ta eklendi)

Fikir: modelin iş başında okuduğu, bir işin adım adım yazılı hali olan "beceri dosyaları" (SKILL.md tarzı). Dış bir ölçümde (84 görev) küçük bir model bu dosyalarla %27,7, en büyük model dosyasız %22,0 almış; tek kaynak, temkinli okunmalı. 12B için anlamı: düşük donanımda bilgi kapasitesi sınırlı kalacağından, JIFRAF'ın kendi işlerinde yöntemi dosyadan izlemek açığın bir kısmını kapatır. Dosya yöntem öğretir, bilgi eklemez.

| Adım | Ne zaman | İş |
|---|---|---|
| 1 | Ara 2026 | JIFRAF beceri kütüphanesi biçimi: başlık, ne zaman kullanılır, adımlar, örnek, yasaklar; ilk 10-20 beceri (karar, rapor, kod düzeni, Türkçe yazım) |
| 2 | 2B pilot öncesi | SFT veri türü: "beceri dosyası + görev → dosyaya uyan çözüm"; dosyasız eşleri ve yanlış dosya verilen karşı örneklerle |
| 3 | 500M / 2B | Küçük ölçüm: aynı görevler dosyalı ve dosyasız; ölçüt dosyalıda belirgin artış ve yanlış dosyayı yok sayabilme |
| 4 | 12B SFT | Beceri izleme SFT karışımına girer; karar başlığıyla (JEV) hangi becerinin yükleneceği seçimi |
| 5 | Çalışma zamanı | Gerektiğinde yükleme (hepsi değil); bağlam ve KV önbellek bütçesi: beceri başına ~1-3K token |

---

### LoRA kuralı (19 Kas, BELLEK_PLANI bölüm 17)

Ön eğitimde LoRA yok; ön eğitim sıfırdan ve tam. (15 Ara düzeltmesi: 12B sıfırdan değil, Qwen tohumundan devralınır; kural "devam eğitimi tam parametreli, LoRA yalnız sonra" diye okunur.) 12B ön eğitimden sonra JIFRAF işleri için **birleştirilmemiş** alan/görev adaptörleri: dikkat + ortak uzman (+ istenirse router), routed uzmanlara yok. 12B'de r=16 ~11M parametre, ~22 MB. Asıl ölçüm 500M kapısında (2 tohum; ölçüt: tam ayar kazancının ≥%50'si, genel kayıp ≤ +0,01).

---

## 5. Dışarıdan destek gerekli mi? Evet.

![Hesaplama ihtiyacı](yol_haritasi/hesaplama_ihtiyaci.png)

### Güncel hesap (15 Ara 2026)

Aşağıdaki eski tablo 21 Kasım'da iki varsayımla yazılmıştı: kaynak GPU (H100) olacak ve 12B sıfırdan 1T tokenla eğitilecek. İkisi de değişti: elimizdeki kaynak **TPU v5e** (Kaggle v5e-8 + 300 $ Google Cloud), 12B ise **sıfırdan eğitilmeyecek**, Qwen tohumundan devralınacak (BELLEK_PLANI bölüm 24).

Varsayımlar: v5e çipi 197 TFLOPS bf16, 16 GiB HBM. Cloud fiyatı ~1,20 $/çip-saat (isteğe bağlı; bölge ve indirimle değişir, doğrulanmalı), yani 300 $ ≈ 250 çip-saat. Kaggle v5e-8 haftada ~20 saat = 160 çip-saat. MoE'de hesap aktif parametreyle: 12B 1,96B aktif → token başına ~1,2e10 FLOP; 2B faz 2 0,57B aktif → ~3,4e9. MFU aralığı %14 (gerçekçi) – %35 (iyimser).

| Aşama | Gereken | Kaggle (haftada 160 çip-saat) | 300 $ (250 çip-saat) |
|---|---|---|---|
| 2B faz 2 (0,57B aktif), 10B token | ~3,4e19 FLOP ≈ 140-340 çip-saat | ~1-2 hafta, **yapılabilir** | ~7-18B token (MFU'ya göre) |
| 12B sıfırdan, Chinchilla (240B token) | ~2,8e21 FLOP ≈ 11-28 bin çip-saat (~13-34 bin $) | 1,4-3,4 yıl, **yapılamaz** | işin %1-2'si |
| 12B devam eğitimi (Qwen tohumu, 15-20B token) | ~1,8-2,4e20 FLOP ≈ 0,7-2,4 bin çip-saat | ~5-15 hafta, **yapılabilir** | ~2-5B token |
| Bir Kaggle haftası, 12B | — | ~1,35B (%14) – 3,4B (%35) token | — |

**Eğitim belleği (12B, Muon; `raporlar/bellek_12b.md`, dal `bellek-12b-bf16-dondur`):** MaxText varsayılanı (ağırlık, gradyan, momentum fp32) **146,6 GB**, faz 2 koşucusunun bugünkü ayarı (momentum bf16) **122,3 GB**. v5e-8'in toplam HBM'i 128 GiB (137,4 GB); çip başına 14,2 GiB durum + geçici bellek 16 GiB'i aşıyor, **sığmıyor**. Tümü bf16 + rastgele yuvarlama (`param_update_stochastic_rounding=true`) **73,3 GB** (çip başına 8,5 GiB durum, geçicilerle 14-22 GiB): sınırda, TPU derlemesi göstermeli; küçük modelde kalite bedeli +0,0004 bpb. Bu rakamlar 96K bağlı sözlükle; Qwen sözlüğü ve ayrı lm_head ile parametre 12,13B → 12,67B, durum belleği ~%4 artar. Sığmazsa seçenekler: yönlendirilen uzmanları dondurmak (yamayla 30 GB, kalite bedeli +0,017 bpb) ya da 300 $'ın bir kısmıyla kısa süre daha büyük dilim (ör. v5e-16) kiralamak.

**Sonuç:** 2B ücretsiz kaynakla yürür. 12B'nin yolu sıfırdan 1T token değil: Qwen tohumundan devralma (upcycling ya da REAP budama; `reap-qwen3` dalında ölçülüyor), çok öğretmenli damıtma (BELLEK_PLANI bölüm 26) ve 15-20B tokenlık devam eğitimi. Bu, Kaggle + 300 $ ile birkaç ayda yapılabilir; asıl engel hesap değil bellek (yukarıda).

### Eski hesap (21 Kas; GPU ve sıfırdan 1T token varsayımı, artık geçerli değil)

Kaba hesap (Kaggle haftada ~60 T4-saat; 1 H100 ≈ 20 T4 varsayımı):

| Aşama | Gereken | Yalnız ücretsiz Kaggle ile |
|---|---|---|
| 80M | ~15 T4-saat | Yapıldı |
| 500M ablasyon (4 kol × ~3B token) | ~200 T4-saat | **3-4 hafta, yapılabilir** |
| 2B pilot (300B token) | ~600 H100-saat (~1,5-2 bin $) | ~4 yıl, **yapılamaz** |
| 12B (1T token) | 8-13 bin H100-saat (20-40 bin $) | **yapılamaz** |

Sonuç: Mart 2027'ye kadarki her şey ücretsiz kaynakla yürür. Nisan 2027'den itibaren dış hesaplama olmadan takvim durur.

### Seçenekler (öneri; hiçbiri gönderilmeyecek, karar Patron'un)

Gönderilenler (Patron onayıyla): Google TRC (14 Kas), Tech Istanbul Ön Kuluçka (20 Kas). Diğerleri Patron onayı olmadan gönderilmez; koşulları bu oturumda yeniden doğrulanmadı.

| Seçenek | Durum / koşul | Ne sağlar | Öneri |
|---|---|---|---|
| Google TPU Research Cloud | **Gönderildi (14 Kas)** | Ücretsiz TPU, sonuçları açık paylaşma koşulu | Bekle; PyTorch/XLA hazırlığını şimdiden yap |
| Herkes İçin GPU (Sanayi ve Teknoloji Bak.) | Çağrı ~Şubat 2027; **dosya hazır (19 Kas)** | Yerli GPU kümesi | **İkinci başvuru**; dosyaya 500M ilk sonuçları eklenecek |
| Tech Istanbul Ön Kuluçka | **Gönderildi (20 Kas)** | Kurum çatısı, mentor, iş geliştirme | Sonucu bekle |
| Üniversite iş birliği (bir öğretim üyesiyle) | Akademik bağ ister | TRUBA, TÜBİTAK ARDEB kapıları açılır | Orta vadede değerli |
| Şahıs şirketi kurmak | Masraf + yükümlülük | Bulut girişim kredileri (Google for Startups, AWS Activate, Microsoft, NVIDIA Inception), EuroHPC Fast Lane | Kredi gelmezse değerlendir |
| Kiralık GPU (RunPod, Lambda, vast.ai) | Ücretli, H100 saati ~2-3 $ | 2B pilot ~1,5-2 bin $ ile yapılabilir | En hızlı yol; bütçe kararı gerekir |
| Colab Pro / Kaggle dışı ücretsiz kotalar | Ayda ~10 $ civarı | 500M aşamasında ek GPU | Ucuz ara çözüm |

### Eğitimi hızlandıran teknik kaldıraçlar (para gerektirmez)

- **Muon (doğrulandı):** T4'te aynı adımda AdamW'den 0,227 düşük kayıp, adım maliyeti yalnız ~%2. Aynı kayba daha az adımla varılır; tüm takvimi kısaltır.
- **WSD takvimi (doğrulandı):** GPU'da kosinüsten 0,03 iyi; asıl değeri eğitimin yarıda bırakılıp uzatılabilmesi (kredi parça parça gelirse önemli).
- **Grouped-GEMM uzman çekirdeği:** şimdiki Python döngüsü GPU'yu boşa harcıyor; en büyük hız kazancı burada.
- **Damıtma (açık bir öğretmenden):** 1T token ihtiyacını azaltabilir; öğretmen yalnız eğitim sinyali, ürün modeli bizim. (15 Ara: devralınan Qwen tohumuyla birlikte 12B'nin asıl yolu.)
- **Veri kalitesi:** kural tabanlı puanlayıcı doğrulanmadı; etiketli küçük örneklem gerekir.

---

## 6. Riskler

| Risk | Etki | Önlem |
|---|---|---|
| Kredi gelmez | 2B ve 12B durur | Herkes İçin GPU + kiralık GPU bütçesi seçeneği |
| 2-bit QAT kalite kaybı büyür | Bellek hedefi 4,4 GiB'e (3 bit) çekilir | **Ölçüldü:** 80M'de +0,068; öneri 3 bit, K1'de karar. 15 Ara: 2B'de 2 bit elendi (W2 +1,77 bpb); 3 bit yalnız QAT/GPTQ ile (eğitimsiz +0,16); hedef Qwen sözlüğüyle ~4,6 GiB |
| Yerellik zayıf (ölçüldü: +0,03 bedelle %30) | 4 GB hedefinde sayfalama yavaş kalabilir | Yerellik kapalı; çıkarımda önbelleğe göre yönlendirme (E1) ve önden yönlendirme (E2); 8 GB'ta uzmanlar zaten RAM'e sığar |
| ~~Muon GPU'da avantajını kaybeder~~ | - | **Kapandı:** T4'te -0,227, maliyet ~%2 |
| K1 koşusu tek tohum | Bit kararı yanlış olabilir | **Muhtemelen gerçek** (fark +0,068, aynı tohumla eşli, eğri boyunca 0,045-0,068) ama ≥2 tohumla doğrulanmadı; 500M'de iki tohum |
| **Tek tohum gürültüsü (yeni, 19 Kas)** | 0,02-0,03'lük farklar yanlış okunur, nötr fikir "kazanç" sanılır | Bağımsız set, eşleştirilmiş ölçüm, bpb, ≥2 tohum; sonuçlarda kanıt düzeyi yazılır |
| K1b ile K1 kıyaslanamayabilir | Uzman biti yanlış seçilir | Veri/tokenizer aynı değilse kıyas bağımsız sette bpb ile |
| Türkçe veri yetersiz | Türkçe kalite düşer | Sentetik ders kitabı verisi, tr_academic toplayıcı |
| Colab koşuları kopuyor | Sonuç kaybı | Uzun koşular yalnız Kaggle'da |

---

## 7. Hemen sonraki adımlar

1. ~~K1 koşusu~~ (17 Kas bitti, BELLEK_PLANI bölüm 15).
2. ~~Kaggle hız A/B~~ (bitti: gruplu çekirdek T4'te 1,78x, BELLEK_PLANI 14d); ~~E2(b) önden yönlendirme~~ (bitti: bedel +0,023, ölçüt +0,02 sınırında; BELLEK_PLANI 14e).
3. **Bugün:** K1b sonuçlarını okumak (~13:00 ve ~15:00 İstanbul), BELLEK_PLANI'ya yazmak; veri/tokenizer K1 ile aynı mı kontrol etmek.
4. K1, E2b ve K1b kontrol noktalarını bağımsız sette (bpb, eşleştirilmiş) ölçmek: 8 Aralık kararının asıl dayanağı.
5. ~~Yenilik taraması~~ (21 Kas bitti, BELLEK_PLANI bölüm 18): Hyperball, grup ölçeği, momentum ısınması, sıfır başlatma bu ölçekte nötr/zararlı; **lr 1,2e-3, 6e-4'ten iki tohumda −0,05** (CPU rejimi) ve **geç QAT üçlü–3 bit farkını 0,009'dan 0,003'e** indirdi. **Patron onayladı (21 Kas):** K1c defteri hazır (`kaggle/jifraf12b_k1c_kaggle.ipynb`, plan `raporlar/k1c_plan.md`), K1b bitince Kaggle'da başlatılacak (K1 çıktısı girdi olarak eklenirse veri birebir aynı); 500M planına lr taraması eklendi.
6. CPU: K1 kontrol noktası üstünde E2(a)/E3 yeniden ölçümü; `proto500m` ön ayarı hazır (537M toplam / 103M aktif), 500M ablasyon planı (1.58 ve 3 bit iki tohumla).
7. Faz 2a kapanış raporu.
8. 8 Aralık: K1 karar toplantısı (a: donan tarif, b: uzman biti varsayılanı; Patron karar verir).
