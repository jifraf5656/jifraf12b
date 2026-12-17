# Budanmış Qwen3-30B-A3B (48 uzman): 1B tokenlik onarım koşucusu

Tarih: 17 Aralık 2026. Dal: `onarim-qwen3-uzun` (`onarim-qwen3` üstüne). Defter: `kaggle/onarim_uzun_tpu.ipynb`.

## Kısa sonuç

- Koşucu hazır: Kaggle TPU v5e-8'de 1B token (TR %80 / EN %20), oturumdan oturuma son kayıttan devam eder,
  süre dolmadan kendi durur, son kaydı uzak depoya yükler. Aynı defteri yeniden çalıştırmak yeter.
- Bellek (AOT, v5e-8, MaxText a652251): Muon pdb4 eğitim adımı **14,75 GiB**, TR bpb ölçümü 7,48 GiB,
  sinav_tr adımı 6,77 GiB; sınır 15,75 GiB. Üçü de sığıyor (pay ≈1 GiB).
- CPU'da küçük modelle iki oturumlu uçtan uca deneme geçti: durma, devam, kayıt yükleme/indirme, ölçümler.
  İlk ölçüm torch referansıyla birebir (TR bpb göreli fark 1,6e-8, sinav satır NLL'si en çok 2,7e-7).
- Denenemeyen kısım: HF Hub ve Kaggle Dataset yükleme/indirme kodu (bu ortamdan ikisi de kapalı). Mantığı
  yerel hedefle aynı, ama gerçek ilk oturum bu yolun ilk sınavı olacak.
- Süre tahmini: ≈10–11,5 bin token/sn ile 1B token ≈24–28 saat eğitim, yani 4 oturum ve Kaggle'ın haftalık
  20 saatiyle iki haftaya yayılır.

## 1. Ayarlar

| | |
|---|---|
| Model | Qwen3-30B-A3B-Base, REAP ile katman başına 48 uzman (≈12,4B parametre, aktif ≈3B) |
| Eniyileyici | `opt_type=muon`, `muon_type=maxtext_muon`, `muon_use_all_to_all=true`, consistent RMS 0,2, ağırlık sönümü 0,1, adam_b2 0,95 (`JIFRAF_OPT=adamw` ile AdamW) |
| Hassasiyet | bf16 ağırlık, gradyan ve momentum; `param_update_stochastic_rounding=true` (raporlar/bellek_12b.md §4) |
| Paralellik | FSDP 8, tam remat, `num_vocab_tiling=4`, scan_layers |
| Toplu | pdb 4 x 8 çip x 2048 = 65.536 token/adım, 15.261 adım = 1,0001B token |
| Öğrenme hızı | 2e-5, WSD: ısınma %2, son %10 sönüm, bitiş 0,1 kat |
| Ölçüm | her 763 adımda (≈50M token) TR bpb (249 belge, reap_qwen3.py ile aynı) ve sinav_tr (400 soru, eq1a ölçüsü: acc ve acc_bayt, alan bazında) |
| Kayıt | her 1526 adımda (≈100M token) ve oturum sonunda; kayıt ≈50 GB (bf16 ağırlık + Muon momentumu) |
| Veri | `veri_onarim.py`: TR %80 / EN %20, ölçüm setiyle 8-gram sızıntı yasağı; sinav_tr soruları da yasak listesinde (pasaj, soru, seçenekler ayrı ayrı) |

Adım sayısı oturumlar arasında değişmez (`JIFRAF_TOK_M` sabit kalmalı), yoksa öğrenme hızı eğrisi kayar.

## 2. Bellek doğrulaması (AOT)

`scripts/onarim/aot_uzun.py`, koşucunun üç programını v5e-8 topolojisi için derler; sonuç
`raporlar/onarim_uzun_aot.json`. Programlar sırayla çalışır, aynı anda bellekte yalnız eğitim durumu kalır.

| Yapılandırma | Eğitim adımı | TR bpb adımı | sinav_tr adımı | Durum |
|---|---|---|---|---|
| Muon, pdb4 (varsayılan) | 14,75 GiB | 7,48 GiB | 6,77 GiB | sığıyor |
| AdamW, pdb4 | 14,74 GiB | 10,22 GiB | 9,52 GiB | sığıyor |
| Muon, pdb2 + 2 adım biriktirme | 16,23 GiB gerekiyor | – | – | sığmıyor |

- Çip başı kalıcı durum: Muon 5,92 GiB (ağırlık + momentum), AdamW 8,67 GiB (ağırlık + iki moment).
- Önemli ayrıntı: `--xla_tpu_spmd_rng_bit_generator_unsafe=true` olmadan stokastik yuvarlamanın RNG'si
  eğitim adımını 22,8 GiB'a çıkarıyor. MaxText'in `train.py`'si bu bayrağı kendisi koyuyor, koşucu da
  `train.py` ile çalıştığı için sorun yok; AOT betiği de aynı bayrakla derliyor.
- Yarı toplu + biriktirme yedeği sığmadığı için kapalı (`JIFRAF_YEDEK=1` ile açılır). Bellek yetmezse
  oturum temiz durur, son kayıt yerinde kalır.

## 3. Sırlar ve kayıt hedefi

Kodda anahtar, depo adı ya da kullanıcı adı yok. Hepsi Kaggle sırlarından (Add-ons > Secrets) ortama
okunur; günlüğe yalnız bulunan sırların adları yazılır. Eğitim sürecine anahtarlar geçmez.

| Hedef | Sırlar |
|---|---|
| Hugging Face (varsayılan) | `HF_TOKEN` (yazma izinli), `JIFRAF_HF_DEPO` (ör. kullanıcı/jifraf-onarim-kayit; depo yoksa özel açılır) |
| Kaggle Dataset | `JIFRAF_KAYIT_HEDEF=kaggle`, `KAGGLE_USERNAME`, `KAGGLE_KEY`, `JIFRAF_KAGGLE_VERI` (özel açılır) |

Uzak depo düzeni: `kayit/<adım>/` (son tamamlanmış kayıt), `son.json` (hangi adım), `veri/` (ilk oturumda
hazırlanan eğitim verisi; sonraki oturumlar aynı sırayla devam etsin diye), `durum/` (oturum özetleri, ölçüm
geçmişi, kurulum sürüm kilidi, derleme önbelleği).

`son.json` yalnız yükleme bittikten sonra yazılır, eski kayıt ondan sonra silinir; yükleme yarıda kesilirse
önceki kayıt devam noktası olarak kalır. HF'de silinen kayıtlar geçmişte yer tutmasın diye geçmiş sıkıştırılır.

## 4. Oturum akışı

1. Sırlar okunur, uzak `durum/` ve `son.json` indirilir.
2. Aynı anda: MaxText kurulumu (önceki oturumun sürüm kilidiyle), son kaydın indirilmesi, verinin indirilmesi.
   İlk oturumda bunun yerine HF'den model indirilip 48 uzmana dönüştürülür ve veri hazırlanıp arka planda yüklenir.
3. Eğitim. Arka plan yükleyici her yeni kaydı uzak depoya gönderir. Bekçi, oturum bitişinden yükleme süresi
   (ilk oturumda 35 dk, sonra önceki oturumların en uzununun 1,3 katı) ve 12 dk kayıt payı kadar önce dur
   dosyası bırakır. MaxText o adımı bitirir, son kaydı alır ve çıkar. Temiz çıkış gecikirse süreç durdurulur.
4. Son kayıt yüklenir, `durum/` yazılır, `/kaggle/working/onarim_uzun/ozet.md` tüm oturumların ölçüm
   tablosunu ve kalan süreyi gösterir. Eğitim bitince `durum/bitti.json` yazılır.

Kayıp ani sıçrarsa (son 20 adım ortalaması uzun ortalamanın 0,25 üstünde) süreç durdurulur ve son kayıttan
bir kez yeniden başlatılır.

## 5. CPU uçtan uca deneme

`scripts/onarim/test_uzun_cpu.py`: küçük rastgele Qwen3-MoE (8 uzmandan 6'sı tutulur), koşucu Kaggle'daki
gibi gömülü kodla iki ayrı oturum olarak, uzak depo yerine yerel dizinle çalışır.

| Denetim | Sonuç |
|---|---|
| İlk TR bpb ölçümü torch referansıyla | 5,38875 / 5,38875 (göreli fark 1,6e-8) |
| sinav_tr satır NLL'leri torch ile (1.600 satır) | en büyük göreli fark 2,7e-7; acc 0,19 ve acc_bayt 0,2325 aynı |
| Oturum 1, 5. adımda dur dosyası | temiz çıkış, 6. adım kaydı yüklendi |
| Oturum 2 | uzaktan durum, kayıt ve veri indirildi, 7. adımdan devam, 12. adımda bitti, bitti.json |
| Ölçüm adımları | 1, 5, 9: iki oturum boyunca tekrarsız ve eksiksiz |
| Eğitim | TR bpb 5,3887'den düşüyor |

Denemede bulunup düzeltilenler: MaxText a652251'de `save_checkpoint_on_start` varsayılan olarak açık; ilk
oturumda 0. adımda gereksiz 50 GB'lık kayıt alıp yükleyecekti. Kapatıldı.

## 6. Riskler ve açık noktalar

- **HF ve Kaggle yolları denenmedi.** Bu ortamdan ikisine de erişim yok. İlk oturumun ilk dakikalarında
  `HEDEF.dene()` yazma iznini sınar; hata varsa eğitim başlamadan durur.
- **Yükleme süresi.** 50 GB kaydın Kaggle'dan HF'ye ne kadar sürdüğü bilinmiyor; 35 dk ≈24 MB/sn varsayıyor.
  Gerçek süre ölçülür ve sonraki oturumlar ona göre daha erken durur.
- **HF depolama.** İki kayıt bir süre birlikte durur (≈100 GB). Özel depo kotası yetmezse yükleme hata verir;
  önceki kayıt devam noktası olarak kalır.
- **Kaggle Dataset hedefi.** Her sürüm her şeyi baştan yükler; kayıt, durum ve veri aynı sürümde gider. Veri
  seti boyut sınırı ve yükleme hızı belirsiz; HF varsayılan olarak bunun için seçildi.
- **Disk.** İlk oturumda HF indirmesi (≈61 GB) ve dönüştürülmüş kayıt, sonra diskte en çok iki yerel kayıt
  (≈100 GB) tutulur. Kaggle TPU makinesinin boş diski bunlara yetmezse `JIFRAF_YEREL_KAYIT=1` ile tek kayıt
  tutulabilir (yükleme sürerken silinme riski var).
- **Hız.** MaxText'in FLOP hesabı Muon'un Newton-Schulz işini saymaz; önceki rapora göre adım başına ≈%18
  ek iş. Bu yüzden tahmin 11,5 bin yerine ≈10 bin token/sn olabilir. Defter gerçek hızı ölçüp yazar.
- **Ölçüm süresi.** sinav_tr TPU'da 50 toplu (32 satır) ileri geçiş; TR bpb ile birlikte birkaç dakika
  tutar, 20 ölçümde toplam ≈1 saatten az.

## 7. Dosyalar

- `kaggle/onarim_uzun_tpu.py`: koşucu. `kaggle/onarim_uzun_gen_nb.py`: defter üreticisi (scripts/onarim,
  tr_alt14.jsonl ve sinav_tr sorularını gömer). `kaggle/onarim_uzun_tpu.ipynb`: üretilmiş defter.
- `scripts/onarim/maxtext_uzun_yama.py`: MaxText'e dur dosyası ve sinav_tr adımı ekler (eval yamasının üstüne).
- `scripts/onarim/sinav_npz.py`: sinav_tr'yi MaxText eval toplusuna çevirir, puanlar.
- `scripts/onarim/kayit_esitle.py`: HF / Kaggle / yerel kayıt eşitleme ve arka plan yükleyici.
- `scripts/onarim/veri_onarim.py`: paralel işçi ve ek sızıntı yasağı eklendi.
- `scripts/onarim/aot_uzun.py`, `raporlar/onarim_uzun_aot.json`: bellek doğrulaması.
- `scripts/onarim/test_uzun_cpu.py`: CPU uçtan uca deneme.
- `degerlendirme/sinav_tr/tum_sorular.jsonl`: tpu-2b dalındaki sinav_tr soruları (aynı dosya).
