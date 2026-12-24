# LLM yenilik taraması, Aralık 2026 (24 Aralık)

Patron: "bir sürü yenilik oluyor, derin ve cesurca araştır, bir şeyler yapalım."
Kapsam: Kasım taraması (raporlar/yenilik_tarama_plan.md, BELLEK_PLANI 18-27) tekrarlanmadı; yalnız yeni olanlar.

## 1. Sektörün Aralık 2026'da vardığı yer (bize ne söylüyor)

| Yenilik | Kim kullanıyor | Bizde var mı |
|---|---|---|
| **Engram / n-gram bellek tablosu** (koşullu bellek: son 2-3 token'ın n-gram'ı ile O(1) tablo okuma, kapılı olarak artık akışa eklenir) | DeepSeek (2601.07372, 27B'de eşit FLOP MoE'yi geçti: MMLU +3,4, BBH +5,0, MATH +2,4, NIAH 84→97), DeepSeek-V4.1-Flash, **Qwen4-35B-A3B (4 Ara, Apache-2.0): 20,5B parametre bu tabloda** | **YOK, hiç incelenmedi** |
| **Tablo SSD/RAM'de** (adres belirleyici → önceden getirme, token başı 16 satır okunur) | Qwen4: tablo mmap ile NVMe'de, etkin RAM/VRAM %30+ düşüyor; GateRQ (2610.35985): tablo 1-bit artık merdiven, GPU belleği 7,8x az, kayıp 0,2 puan | Bizim düşük RAM hedefimizle birebir |
| **Hiper-bağlantılar (mHC, 2512.24880)**: 4 paralel artık akış, öğrenilen kapılarla karışır | Qwen4, DeepSeek | YOK |
| **Hibrit dikkat**: 3 Gated DeltaNet + 1 seyrek tam dikkat | Qwen4 (QSA: 4'lü grup, 2.048 seçili token), Qwen3.x-Next | Mamba2/MLA 500M'e ertelenmişti |
| **Yerleşik MTP taslakçı** (derinlik 2 → 1,3-1,4x çözme hızı) | Qwen4 | selfspec (LayerSkip) var |
| **Üretken veri kürasyonu** (2612.02061): LLM bir doğal dil şartnamesiyle ham HTML'i eğitim metnine çevirir/atar, sonra 26M+68M'lik damıtılmış kaskad; 1B-2,9B'de bpb %12,9'a kadar düşük, DCLM'in 13,5 katı token | akademik, kod açık | D1 "yeniden yazım" deneyimiz var, kaskad yok |
| **Mix Merge** (2612.34421): farklı veri karışımlı geç koşuların ckpt'lerini ortalama, ek maliyet 0 | Ling-3.0 | WSD ckpt ortalaması önerilmişti, uygulanmadı |
| **DAMG büyütme** (2612.30244): derinlik (orta katman kopya + artık kapı) ve genişlik büyütme + zorluk sıralı veri, %42,5 daha az FLOP | akademik | BUYUME_PLANI'na doğrudan uyuyor |
| **Türkçe: TÜBİTAK BİLGE (11 Ara)**: 9B ve 1B sıfırdan, 250B seçilmiş Türkçe token, ~1,4 token/kelime; TR ortalama 59,3 (Qwen3-8B 58,5) ama GSM8K-TR 51,5 (Qwen 66,3). 1B yakında. bilge.gov.tr | yerli rakip + öğretmen/ölçüt adayı | sinav_tr'de kıyas yok |

## 2. Cesur öneriler (bize uyan, ücretsiz kaynakla)

### C1. "Türkçe Engram": JIFRAF'ın kendi n-gram belleği (EN BÜYÜK KALDIRAÇ)
Neden bize çok uygun:
- Türkçe eklemeli: "ev-ler-imiz-den" gibi ek zincirleri tam da 2-3 token'lık n-gram. Engram'ın kazandığı yer (yerel örüntüyü ezberden çekip derin katmanları akıl yürütmeye bırakmak) Türkçede İngilizceden büyük olmalı.
- Düşük RAM hedefimiz: tablo hesaplama değil okuma; disk/RAM'de durur, GPU/VRAM'e girmez. "12B'yi 8 GB'da çalıştır" hedefinin parametre bütçesinin büyük kısmı tabloya kayabilir (Qwen4: 56B'nin 20,5B'si tabloda).
- 3 bit/1-bit artık nicemleme tabloda da işliyor (GateRQ).
- Kelebek etkisi: tablo boyutu çıkarım hızını neredeyse etkilemez (16 satır okuma), büyütmede (2B→12B→24B) tablo ayrı büyütülebilir; ama tablo eğitimde Adam durumu ister → seyrek güncelleme (yalnız okunan satırlar) şart.

Yol (emek çöpe gitmez):
1. **E-0 (CPU, bugün):** model.py'ye `engram` modülü (n-gram hash → çok başlı tablo → kapı → kısa evrişim), varsayılan KAPALI + test. proto_cpu ölçeğinde eşit FLOP kıyas: taban vs Engram (tablo parametresi ekstra). Ölçüt Kasım kuralı: bağımsız sette Δbpb ≤ -0,03 umut verici.
2. **E-1 (Kaggle T4, sonradan takma):** mevcut 2B ikiz ckpt'si DONDURULUR, yalnız Engram tabloları + kapılar eğitilir (TinyEngram Qwen3-0.6B'de bunu yaptı). Sıfır başlatılmış kapı → başlangıçta model birebir aynı, risk yok.
3. **E-2 (TPU):** MaxText'te artık `layers/engram.py` var (DeepSeek-V4.1 için). 2B faz 2'nin devamında veya 12B tarifinde aday. Bizim sabitlediğimiz a652251 sürümünde yok, yama gerekir.

### C2. BİLGE ile yüzleşme (hemen, ucuz)
BİLGE-9B'yi (ve çıkınca 1B'yi) sinav_tr + sinav100 cetvelimizle ölç. 2B ikizimizin Türkçe yerini dürüst gösterir; başvurularda (İTÜ, Tech İstanbul) "TÜBİTAK modeline göre" cümlesi kurulur. Lisans/indirme formu Patron'un eli gerektirebilir. Ayrıca BİLGE tokenizer'ı (1,4 tok/kelime) bizim 64K unigram ile kıyaslanmalı.

### C3. Üretken kürasyon kaskadı (veri, Kaggle)
Gemini/Groq kolumuzla birkaç bin Türkçe belgeyi şartnameye göre etiketle, 26M'lik küçük bir sınıflandırıcıya damıt, FineWeb2-HQ TR havuzunu CPU/Kaggle'da süz. Hedef: aynı ham havuzdan daha çok ve daha temiz Türkçe token (Türkçe verinin az olması bizim asıl darboğazımız).

### C4. Bedava kazançlar (kurcalama değil, ek koşu gerektirmez)
- Mix Merge / ckpt ortalaması: 2B faz ckpt'lerinden son 3-5 tanesini ortala, tek ölçüm.
- DAMG derinlik büyütme: BUYUME_PLANI'nda 2B→4B geçişinin yöntemi olarak yaz.
- mHC: 12B tarifine aday (sonradan takma zor, sıfırdan eğitimde girmeli).

## 3. Önerilen sıra
1. C1 E-0 kodu + CPU ölçümü (paralel, bugün başlar).
2. C2 BİLGE ölçümü (Patron indirme formunu doldurursa).
3. C1 E-1 2B ikize Engram takma (Kaggle).
4. C3 kürasyon kaskadı.

Kaynaklar: arxiv 2601.07372, 2610.35985, 2512.24880, 2612.02061, 2612.34421, 2612.30244, 2612.06578, 2612.18451; huggingface.co/blog/qwen4; github.com/AutoArk/TinyEngram; unite.ai BİLGE haberi; MaxText src/maxtext/layers/engram.py.

## 4. Üçüncü göz (Opus 5.5; Fable kredisi bitik) ve ilk ölçüm, 24 Ara

Üçüncü gözün itirazları:
- 40M CPU'da 800-2000 adım Engram için yanıltıcı (tablo yerel istatistiği hızlı ezberler, erken sahte öne geçiş). CPU yalnız duman testi. Gerçek kıyas 150-300M, 2-5B token, Kaggle; eşit etkin FLOP + eşit toplam seyrek parametre (uzman parametresinin bir kısmı tabloya, ρ taraması). Kontrol kolu: yalnız girişte hash'li n-gram gömmesi (Over-Encoding, 2501.16975).
- E-1 tuzakları: tablo rastgele + çıkış izdüşümü sıfır (ikisi sıfırsa öğrenmez); erken katmana takılırsa geri yayılım maliyeti tam eğitimin ~2/3'ü; çok başlı asal boyutlu hash; satır bazlı Adagrad/tembel Adam, tabloya WD yok; kanonik ID sıkıştırma; sonuç 3 bit modelde ölçülmeli.
- Sıra değişsin: C4 (ckpt ortalaması) → C2 (BİLGE) → C3 pilotu (veri asıl darboğaz) → 150-300M ρ taraması → E-1.
- Kaynak uyarısı: Qwen4/GateRQ/BİLGE/2612.* bilgi kesiminden sonra. Biz Qwen4 HF blogunu, GateRQ PDF'ini, BİLGE haberini ve MaxText engram.py dosya adını birincil kaynaktan okuduk; 2612.* makalelerin yalnız özetleri okundu.

İlk ölçüm (CPU, 2M token, faz1mini HQ shard, 32K unigram):

| set | 2-gram tekil/token | 2-gram tekrar payı | 3-gram tekil/token | 3-gram tekrar payı | 3-gram ilk 100K satır kapsar |
|---|---|---|---|---|---|
| tr_web | 0,338 | 0,773 | 0,666 | 0,434 | 0,334 |
| tr_wiki | 0,345 | 0,758 | 0,680 | 0,403 | 0,337 |
| en_edu | 0,165 | 0,911 | 0,476 | 0,640 | 0,501 |

Sonuç: "Türkçede Engram kazancı daha büyük" varsayımı DESTEKLENMEDİ. Türkçe n-gram'lar aynı token sayısında İngilizcenin ~2 katı çeşitli; tablo daha geç dolar, aynı kapsam için ~2 kat satır ve daha çok token ister. Engram yine aday ama "bedava kazanç" değil, veri miktarına bağlı. (Uyarı: küçük örnek, 32K sözlük, en_edu dar alan.) Betik: /tmp'de geçici, sonuç burada.
