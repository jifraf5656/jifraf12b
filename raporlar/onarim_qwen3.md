# Budanmış Qwen3-30B-A3B (48 uzman) onarımı: hız ve maliyet

Tarih: 16 Aralık 2026. Dal: `onarim-qwen3` (`reap-qwen3` üstüne).

## Kısa sonuç

- Budanmış model (katman başına 48 uzman, toplam ≈12,0B, aktif ≈3,0B) Kaggle TPU v5e-8'e sığıyor
  (AdamW, bf16, FSDP 8, tam remat: çip başına ≈14,8 GiB / 15,75 GiB).
- Hız (faz2'nin gerçek koşusundan ölçülen MFU %15,1 ile): **≈11.500 token/sn**, saatte ≈41,6M,
  Kaggle haftasında (20 sa v5e-8) **≈0,83B token**. MFU %10–30 aralığında: 7.600–22.900 token/sn.
- Onarım eğrisi burada ölçülemedi (bu ortamdan Hugging Face ve Kaggle kapalı, TPU/GPU yok).
  Ölçümü yapan Kaggle defteri hazır: `kaggle/onarim_qwen3_tpu.ipynb`. 50M token, iki koşu (A: tüm
  parametreler, B: yalnız yönlendirici + uzmanlar), her 2,5M tokende TR bpb; ≈3–3,5 saat, haftalık
  kotanın ≈%16'sı.
- 0,80'e inmek için gereken token sayısı bilinmiyor; aşağıdaki senaryo tablosu her durumda maliyeti verir.
  Defter bittiğinde `ozet.md` doğrudan "kaç M token / kaç saat / kaç Kaggle haftası" satırını yazar.

## 1. Hız (MaxText a652251, v5e-8 için AOT derleme)

Model FLOP'ları MaxText'in `calculate_tflops_training_per_device` hesabı; MFU, faz2 2B'nin Kaggle'daki
gerçek adım süresinden (4,13 sn/adım, 262.144 token/adım) kalibre edildi: %15,11.

| Model | Toplam / aktif | GFLOP/token | Bellek (çip başı) | token/sn (MFU %15) | %10 | %20 | %30 |
|---|---|---|---|---|---|---|---|
| Budanmış Qwen3 48 uzman (pdb4, seq 2048, AdamW) | 12,0B / 3,0B | 20,6 | 14,8 GiB | **11.548** | 7.644 | 15.287 | 22.931 |
| JIFRAF-12B hedef mimari (j12, pdb4) | ≈12B / ≈2B | 13,4 | 14,8 GiB | 17.815 | 11.792 | 23.583 | 35.375 |
| JIFRAF 2B faz2 (pdb16, ölçülen) | 2B / 0,57B | 3,75 | 12,8 GiB | 63.473 | – | – | – |

Notlar:
- pdb 1, 2, 4, 8 hepsi sığıyor; bellek pdb ile neredeyse değişmiyor (tepe optimizer adımında).
- Muon'un Newton-Schulz işlemi MaxText FLOP'una girmiyor. Budanmış Qwen için pdb4'te adım başına
  ≈%18, JIFRAF-12B için ≈%33 ek iş tahmin ettim; onarım için bu yüzden AdamW seçildi
  (Qwen de AdamW ile eğitildi).
- 12B FSDP'de gerçek MFU faz2'den farklı çıkabilir. Defter gerçek adım süresini ölçüp `tok_sn` olarak yazıyor.

## 2. Maliyet: onarım senaryoları (budanmış Qwen, 11.548 token/sn)

Kaggle haftası = 20 saat v5e-8 (YOL_HARITASI'ndaki 160 çip-saat). GCP v5e fiyatı Google'ın
fiyat sayfasından (us-central1, 16 Ara 2026): isteğe bağlı 1,20 $/çip-sa (v5e-8 = 9,60 $/sa),
spot 0,60 $/çip-sa (4,80 $/sa).

| 0,80 için gereken token | v5e-8 saati | Kaggle haftası | GCP isteğe bağlı | GCP spot |
|---|---|---|---|---|
| 50M | 1,2 | 0,06 | 12 $ | 6 $ |
| 200M | 4,8 | 0,24 | 46 $ | 23 $ |
| 500M | 12,0 | 0,60 | 115 $ | 58 $ |
| 1B | 24,1 | 1,2 | 231 $ | 115 $ |
| 2B | 48,1 | 2,4 | 462 $ | 231 $ |

## 3. Karşılaştırma: 2B'den büyütme yolu (~10B token)

| Yol | Başlangıç TR bpb | 10B token süresi | Kaggle haftası | GCP isteğe bağlı | spot |
|---|---|---|---|---|---|
| 2B faz2'yi 10B token eğitmek | ≈1,20 | 43,8 sa | 2,2 | 420 $ | 210 $ |
| 2B'yi JIFRAF-12B'ye büyütüp 10B token | (büyütme sonrası) | 156 sa | 7,8 | 1.497 $ | 748 $ |
| Budanmış Qwen'i 10B token (kıyas için) | 1,063 | 240 sa | 12,0 | 2.309 $ | 1.155 $ |

Okuma: budanmış Qwen 0,80'e 1B tokenin altında dönerse (≈1,2 Kaggle haftası, ≈230 $), 2B'yi 10B
tokenle eğitmekten daha ucuza ve çok daha iyi bir noktaya (0,79'a yakın) varır; 2B'nin 10B sonunda
nereye ineceği belli değil. 2B'yi 12B'ye büyütüp 10B token eğitmek ise ≈7,8 hafta sürer. Karar,
defterin ölçeceği eğriye bağlı: eğri 2B tokenin üstünü gösterirse iki yol birbirine yaklaşır.

## 4. Kaggle defteri: nasıl çalıştırılır

1. Kaggle'da yeni defter, Hızlandırıcı: TPU v5e-8, İnternet açık.
2. Girdi olarak `newaff/jifraf-reap-qwen3-sonuc` veri setini ekle (REAP puanları `reap_puanlari.json`).
3. `kaggle/onarim_qwen3_tpu.ipynb` dosyasını yükle ve "Save Version → Run All" ile arka planda çalıştır.
   Kod defterin içine gömülü; GitHub'a erişim gerekmez.
4. Çıktı: `/kaggle/working/onarim/` altında `A_tr_bpb.jsonl`, `B_tr_bpb.jsonl`, `egri.json`, `egri.png`,
   `kosular.json`, `ozet.md`, günlükler.

Ayarlar ortam değişkeniyle değişir: `JIFRAF_TOK_M` (varsayılan 50), `JIFRAF_LR` (2e-5),
`JIFRAF_KOSULAR` (`A,B`), `JIFRAF_PDB` (4), `JIFRAF_EVAL_HER_M` (2,5), `JIFRAF_BITIS_DK` (510).

Defterin yaptığı:
- Qwen3-30B-A3B-Base safetensors'ı parça parça indirip 48 uzmana budanmış MaxText checkpoint'ine çevirir
  (`scripts/onarim/qwen3moe_hf2mt.py`; yönlendirici satırları da tutulan uzmanlara indirgenir, bu REAP'teki
  -inf maskesiyle aynı).
- Eğitim verisi: %80 Türkçe (FineWeb2-HQ tur_Latn), %20 İngilizce (fineweb-edu), değerlendirme setiyle
  8-gram sızıntı süzgeci (`veri_onarim.py`).
- TR bpb, REAP'teki eq0 ölçümüyle aynı (1024 pencere, 512 kaydırma, tr_alt14, 249 belge); MaxText değerlendirme
  döngüsüne küçük bir yama (`maxtext_eval_yama.py`) ile her aralıkta hesaplanır.
- AdamW (β 0,9/0,95, wd 0,1), lr 2e-5, %2 ısınma, son %10 düşüş (WSD); eğri uydurması düşüş noktalarını dışlar.
- `egri_tahmin.py`: bpb(T) = c + a(T+T0)^-b uydurur, 0,80 için merkez ve aralık verir.

## 5. Doğrulama (bu ortamda)

- Küçük rastgele Qwen3-MoE ile CPU uçtan uca testi: MaxText'in 1. adım TR bpb'si torch referansıyla
  aynı (5,388749781 ve 5,388749744; göreli fark 7e-9), sayılan token sayısı eşit, bpb düşüyor.
- B koşusu maskesi: "freezing 11 of 15 parameter arrays" (dikkat, normlar, gömmeler donuk).
- Defterin tamamı CPU kuru koşusunda (küçük modelle) baştan sona çalıştı: A ve B koşuları, eğri, özet.
- Eğri uydurucu yapay veride: gerçek 49M → tam eğriyle 49M (44–59M), yarısıyla 40M (32–78M).

## 6. Bilinmeyenler

- Onarım eğrisinin kendisi (asıl soru) Kaggle'da koşulunca belli olacak.
- 12B FSDP'de gerçek MFU (faz2 kalibrasyonu varsayıldı).
- Kaggle haftalık kotası 20 saat varsayıldı.
- 0,80'e ulaşmanın 50M tokende mümkün olmayacağı durumda tahmin eğri uydurmasından gelir;
  aralık geniş çıkarsa 200M'lık ikinci bir koşu gerekir.
