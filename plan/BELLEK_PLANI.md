# JIFRAF-12B bellek planı: 12B'yi düşük RAM/VRAM'de çalıştırmak (2026-11-10)

Hedef: 12B modelin zekâsını koruyup çalışma belleğini **4 GB sınıfına**, mümkünse altına indirmek. Modeli sıfırdan kendimiz eğittiğimiz için bunu sonradan sıkıştırarak değil, **eğitimin içine koyarak** yapabiliriz. Hazır model kullananların yapamadığı şey budur.

> **Düzeltme (15 Ara 2026).** Bu belge Kasım'da 12B'nin sıfırdan, kendi 96.256'lık sözlüğümüzle eğitileceği varsayımıyla yazıldı. 2B kararlarıyla bu varsayımlar değişti: 12B **Qwen tohumundan devralınır** (§24), sözlük **Qwen'in 151.936'lık sözlüğü** (ayrı lm_head ile, 2B faz 2 gibi), nicemleme tarifi **3 bit ağırlık + A8 + Hadamard-128**, 3 bit yalnız QAT/geç QAT ya da GPTQ ile; **2 bit elendi** (§27). Bölüm 1, 3, 4, 17, 24 ve 26'daki 12B rakamları buna göre düzeltildi (her yerde "15 Ara" notuyla). Deney bölümlerindeki eski sonuçlar olduğu gibi duruyor.

## 1. Bellek nereye gidiyor

| Parça | Parametre | Not |
|---|---|---|
| Çekirdek (dikkat, 4 yoğun katman, ortak uzmanlar, gömme) | 1,28B (96K bağlı sözlükle); **Qwen sözlüğü 151.936 + ayrı lm_head ile ~1,81B** | Her tokenda çalışır. 15 Ara: gömme 151.936 × 2560 ≈ 389M, lm_head ayrıca 389M (eskiden tek tablo 246M) |
| 20 katman × 64 uzman | 10,85B (%89; Qwen sözlüğüyle %86, toplam 12,67B) | Token başına yalnızca 4/64'ü çalışır |
| KV önbelleği | 8K: 384 MiB, 32K: 1,5 GiB (fp16) | GQA 4 KV kafası sayesinde zaten küçük |

Belleğin %89'u uzmanlarda ve her tokenda bunların yalnızca 1/16'sı kullanılıyor. İki kaldıraç var: **uzmanları daha az bitle saklamak** ve **o an gerekmeyen uzmanları VRAM dışında tutmak**.

## 2. Ölçüm (eğitilmiş proto_cpu, `experiments/bellek_olcum.py`)

**Uzmanları eğitim sonrası nicemleme** (çekirdek tam duyarlıkta, doğrulama kaybı):

| Uzman biti | fp32 | 8 | 4 | 3 | 2 | 1,58 (üçlü) |
|---|---|---|---|---|---|---|
| Kayıp | 2,782 | 2,782 | 2,784 | 2,800 | 3,133 | 3,201 |

3 bite kadar kayıp yok denecek kadar az. 2 bit ve altında eğitim sonrası nicemleme yetmiyor; nicemlemenin eğitimde öğrenilmesi (QAT) gerekiyor.

**Yönlendirme yerelliği** (512 tokenlık pencerede yönlendirmelerin %90'ını karşılayan uzman sayısı, 32 uzmandan): kod 17,5, İngilizce 18,9, matematik 22,2, Türkçe 24. Yani **yerellik kendiliğinden oluşmuyor**; denge kuralı yükü yayıyor. Alanlar arası ayrışma var ama zayıf (JS uzaklığı 0,13–0,28; aynı dilin iki kaynağı 0,04).

Uyarı: bunlar 22M aktif parametreli, az eğitilmiş bir modelin sonuçları. Yön gösterir, 12B için kanıt değildir.

## 3. Tasarım: üç kaldıraç

**K1. Düşük bit uzmanlar (QAT).** Uzman ağırlıkları eğitim boyunca 2 bit ya da üçlü olarak nicemlenir, türev düz-geçiş kestirimiyle akar. Çekirdek 4 bit kalır. Kodda hazır: `--expert-bits 2`. (15 Ara: karar uzman 3 bit + A8 + Hadamard-128; 2 bit 2B ölçümünde elendi, bölüm 15 ve 27.)

**K2. Belge içi yönlendirme yerelliği + uzman sayfalama.** Yeni bir kayıp terimi her belgenin az sayıda uzmanda yoğunlaşmasını ödüllendirir; küresel denge bias kuralıyla korunur. Böylece uzmanlar RAM'de ya da SSD'de durur, VRAM'de yalnızca o konuşmanın sıcak uzmanları tutulur. Kodda hazır: `--locality 0.05`. İlk duman testinde (tiny, 150 adım) yönlendirme entropisi 0,76 → 0,16'ya indi, LM kaybı 6,29 → 6,35 oldu; ancak denge göstergesi bozuldu (1,07 → 3,11), yani katsayı ayarlanmalı ve uzman çökmesi izlenmeli.

**K3. KV önbelleğini 8 bit saklamak.** 32K'da 1,5 GiB → 768 MiB. Standart teknik, çıkarım motorunda yapılır.

## 4. 12B için bellek hesabı (ağırlıklar)

15 Ara düzeltmesi: hücrelerde önce eski değer (96K bağlı sözlük, çekirdek 1,28B), sonra güncel değer (Qwen sözlüğü 151.936 + ayrı lm_head, çekirdek ~1,81B). Fark gömme ve lm_head'den: 4 bitte +0,25 GiB. lm_head bağlanırsa fark +0,07 GiB'e iner.

| Yapılandırma | Tümü bellekte | Uzmanların yarısı VRAM'de | Dörtte biri VRAM'de |
|---|---|---|---|
| Bugünkü plan: tümü 4 bit | 5,65 → **5,90 GiB** | — | — |
| Çekirdek 4 bit + uzman 3 bit (**güncel tarif**) | 4,39 → **4,63 GiB** | 2,49 → **2,74 GiB** | 1,54 → **1,79 GiB** |
| Çekirdek 4 bit + uzman 2 bit (QAT; 15 Ara: elendi) | 3,12 → 3,37 GiB | 1,86 → 2,11 GiB | 1,23 → 1,48 GiB |
| Çekirdek 4 bit + uzman üçlü (QAT; 15 Ara: elendi) | 2,59 → 2,84 GiB | — | — |

Bu tablo aritmetik; kalite tarafı deneyle kazanılacak. Gerçekçi ilk hedef **çekirdek 4 + uzman 3 bit = 4,4 GiB** (şimdiki ölçüme göre neredeyse bedelsiz). (15 Ara: Qwen sözlüğüyle ~4,6 GiB. "Bedelsiz" proto_cpu ölçümüydü; 2B'de eğitimsiz (RTN) 3 bit +0,16 bpb, bu yüzden 3 bit yalnız QAT/geç QAT ya da GPTQ ile, bölüm 27.) İddialı hedef **uzman 2 bit + sayfalama ile 4 GB VRAM'li kartta, hatta 8 GB RAM'li CPU'da 12B**.

## 5. Yeni deneyler (proto80m, Kaggle)

| Deney | Karşılaştırma | Geçme ölçütü |
|---|---|---|
| H Düşük bit uzman | tam / 3 bit PTQ / 2 bit QAT / üçlü QAT | 2 bit QAT'nin kaybı tam duyarlığa göre ≤ +0,03; değilse 3 bit kalır |
| I Yerellik ve sayfalama | locality 0 / 0,01 / 0,05 | %90 kapsama için gereken uzman ≤ %35, kayıp artışı ≤ +0,02, ölü uzman yok |

Riskler: düşük bit QAT büyük ölçekte eğitimi yavaşlatabilir ya da kaliteyi düşürebilir; yerellik uzman çökmesine yol açabilir; sayfalama konu değişiminde gecikme sıçraması yapar. Üçü de 12B'den önce ölçülecek.

## 6. Faz 2a ilk sonuçlar (Kaggle sürüm 4, 2026-11-12) ve açık noktalar

Koşular süre sınırında farklı adımda kesildi (taban 24.000, uzman2bit 18.000 adım), bu yüzden kalite karşılaştırması **adil değil**; eşit adımlı koşu (sürüm 5, 16.000 adım ikisi de) bu yüzden başlatıldı.

| Ölçüm | Taban | Uzman2bit (2 bit QAT) |
|---|---|---|
| Doğrulama kaybı (kendi adımında) | 3,613 | 3,712 |
| Uzman nicemleme kaybı (fp32 / 8 / 4 / 3 / 2 / 1,58 bit) | 3,357 / 3,357 / 3,362 / 3,382 / 4,004 / 4,142 | 3,461 / 3,461 / 3,461 / 3,461 / 3,461 / 3,697 |
| Kendi kendine spekülatif hızlanma (uyarlanabilir) | 1,45x | 1,68x |
| %90 trafik için gereken uzman (pencere, alan başı) | ≈ %34-38 | ≈ %35-38 |

Okuma: sonradan 2 bit PTQ tabanı bozuyor (+0,65), 2 bit QAT 2 bit'e inmeyi neredeyse bedavaya getiriyor. Deney H ölçütü (≤ +0,03) eşit adımda sınanacak. Yönlendirme yerelliği iki modelde de yok (%90 için ≈ %35 uzman), yani sayfalama bugünkü hâliyle fayda vermez; Deney I (`--locality`) bu yüzden şart.

**Fikir (LittleBit, Samsung; doğrulanmadı):** uzman ağırlıklarını düşük dereceli ikili çarpanlara ayırıp ölçek telafisiyle 1 bitin altına inmek. Rapora göre yalnız disk sıkıştırması, çalışma anında 16 bite açılıyor; topluluk modelleri zayıf. 2 bit sonucu iyi çıkarsa "düşük dereceli ikili uzman" varyantı 500M basamağında denenebilir.

**Uyarı (RAM tasarrufunun gerçek olması için):** paketlenmiş depolama + çalışma anı çekirdeği şart. Nicemlenmiş ağırlık 16 bite açılıp bellekte tutuluyorsa tasarruf yoktur. Faz 4'te gerçek RAM/VRAM ölçülecek.

## 7. Faz 2a eşit adımlı sonuç (Kaggle sürüm 5, 2026-11-14)

| Ölçüm (16.000 adım, ikisi de) | Taban | Uzman2bit (2 bit QAT) |
|---|---|---|
| Doğrulama kaybı | 3,697 | 3,753 (+0,056) |
| İlk tahmin isabeti | 0,385 | 0,377 |
| Erken çıkış = tam model uyumu | 0,694 | 0,717 |
| Selfspec kabul (sabit k) / uyarlanabilir hızlanma | 0,76 / 1,67x | 0,60 / 1,55x |

Deney H ölçütü (≤ +0,03) **hafifçe aşıldı** (+0,056). Karar: 2 bit yolu açık kalır ama bedelsiz değildir; seçenekler (a) daha uzun eğitimde farkın kapanıp kapanmadığına bakmak, (b) 3 bit QAT (PTQ'da zaten neredeyse bedelsiz), (c) 2 bit için öğrenilen ölçek (LSQ) denemek.

Deney I ilk veri (Colab, 3000 adım, yerellik yok): %90 trafik için uzmanların %29,6-34,5'i gerekiyor (kod en düşük, Türkçe wiki en yüksek). Yerellik 0,05 ve 0,2 koşuları sürüyor.

## 8. Uzman sayfalama prototipi: ilk gerçek ölçüm (2026-11-14)

Kod: `jifraf12b/paged.py`, test `tests/test_paged.py` (4/4), ölçüm `experiments/sayfalama_olcum.py`, sonuç `runs/sayfalama/sayfalama_sonuc.json`.
Model proto_cpu (40M, 6 MoE katmanı x 32 uzman = 192 uzman), bulut CPU 4 çekirdek, token token üretim düzeni, 3 pencere x 256 token. Kontrol noktası 2 bit QAT ile eğitilmedi; kayıp (4,286) bu yüzden yüksek, burada ölçülen bellek ve hızdır.

- Paket boyutu: uzmanlar fp32 84,9 MB → paketli 5,75 MB (ağırlık başına 2,17 bit, 14,8 kat küçük).
- Doğruluk: sayfalı modelin kaybı her önbellek boyutunda bellekteki 2 bit modelle birebir aynı (4,285653).
- Süreç belleği (RSS): boş süreç 514 MB, tam model 682 MB, uzmansız çekirdek 611 MB.

| Önbellek | Açık uzman | İsabet | tok/s | RSS MB |
| --- | --- | --- | --- | --- |
| %100 | 192 | 0,99 | 89 | 709 |
| %50 | 96 | 0,77 | 62 | 665 |
| %35 | 67 | 0,63 | 62 | 654 |
| %25 | 48 | 0,50 | 52 | 646 |
| %15 | 29 | 0,37 | 45 | 637 |

Yorum:
1. Paketleme çalışıyor ve kayıpsız (QAT değerleriyle birebir). 12B'ye ölçeklersek: uzmanlar ~10,8B ağırlık, fp32 ~43 GB, paketli ~2,9 GB. Yani paketli çekirdek olursa uzmanların TAMAMI 8 GB'a sığar; sayfalama asıl 4 GB hedefi ve 24B+ sürümler için gerekir.
2. Bu referans uygulama açılan uzmanı float32'ye çevirdiği için önbellekteki uzman yine 32 bit yer tutar; gerçek kazanç için paketli ağırlıkla doğrudan çarpan çekirdek (Faz 4) şart.
3. Yerellik zayıf olduğu için küçük önbellekte isabet düşük (%15 önbellekte 0,37) ve hız yarıya iniyor. Deney I'in yerellik kaybı bu sayıyı doğrudan iyileştirmeli; aynı ölçüm yerellikli modelle tekrarlanacak.
4. Küçük modelde RSS farkı az görünür, çünkü 611 MB'ın 514'ü Python/torch'un kendisi.

## 9. Vizyon ablasyonları: Muon ve çok-token tahmin (MTP), 80M (2026-11-15)

Düzen: proto80m (92,6M), bulut CPU, 1000 adım, batch 8 x 256 token (2,05M token), ısınma 100 + kosinüs, exit-frac 0,25, tek tohum. Bütün kollar aynı eğitim pencerelerini ve aynı doğrulama pencerelerini görür (eşli karşılaştırma). Self-spekülatif ölçüm 48 istem x 48 token (`experiments/selfspec_olcum.py`). Koşucu: `experiments/vizyon_ablasyon.sh`, günlükler `runs/vizyon_abl/r1/`.

| Kol | Val kaybı 500. adım | Val kaybı 1000. adım | Top-1 | Çıkış uyumu | Selfspec sabit k=4 (kabul / hız) | Selfspec uyarlanabilir | CPU tok/s (2 iş parçacığı) |
|---|---|---|---|---|---|---|---|
| AdamW (lr 6e-4) | 5,653 | 5,307 | 0,263 | 0,78 | 0,64 / 1,53x | 0,84 / 1,42x | 256 |
| AdamW (lr 1,2e-3) | 5,635 | 5,250 | 0,266 | 0,76 | 0,61 / 1,47x | 0,81 / 1,40x | 249 |
| Muon (lr 6e-4) | 5,411 | 5,021 | 0,299 | 0,80 | 0,68 / 1,59x | 0,86 / 1,49x | 179 |
| AdamW + MTP 0,3 | 5,663 | 5,325 | 0,261 | 0,77 | 0,60 / 1,45x | 0,80 / 1,38x | 223 |
| Muon + MTP 0,3 | 5,408 | 5,055 | 0,294 | 0,80 | 0,69 / 1,60x | 0,86 / 1,46x | 164 |

Yorum:
1. **Muon net kazandı.** Aynı adımda val kaybı 0,29 daha düşük (5,021'e karşı 5,307); AdamW'nin öğrenme hızını iki katına çıkarmak farkı kapatmadı (5,250). Muon, AdamW'nin 1000 adımda vardığı kayba yaklaşık 600. adımda ulaştı (~1,6 kat adım verimi). Çıkış uyumu ve selfspec kabul oranı da iyileşti (0,64 → 0,68).
2. **Maliyet:** CPU'da Muon adımı ~%30 yavaş (Newton-Schulz, 760 matris; aynı biçimli uzmanlar toplu çarpılıyor). Duvar saatiyle de önde görünüyor: Muon'un ~600 adımı (AdamW'nin 1000 adım kaybına eşit) AdamW'nin ~860 adımlık süresine denk gelir. Eşit süreli koşu ayrıca yapılmadı. GPU'da ek yük daha küçük olmalı, T4'te ölçülmedi.
3. **MTP bu ölçekte fayda vermedi.** Ana kayıp biraz kötüleşti (AdamW +0,018, Muon +0,034), selfspec kabul oranı değişmedi (fark gürültü içinde), eğitim %8-13 yavaşladı. MTP başlığının t+2 isabeti 0,28 (ana başlığın t+1 isabeti 0,29). Yayınlardaki kazanç çok daha uzun eğitimde bildirilmiş; 2M tokenlık koşu bunu göremeyebilir. Karar: şimdilik kapalı kalsın (`mtp_weight=0` varsayılan), Kaggle'da uzun koşuda bir kez daha denensin; taslak olarak kullanımı (MTP modülünden ikinci tokenı önermek) ayrı iş.
4. **Sınırlar:** tek tohum, çok kısa eğitim (Kaggle koşusu 16.000 adım), yalnız iki öğrenme hızı. Muon kararı kesinleşmeden önce Kaggle 2xT4'te 80M, eşit adımlı AdamW/Muon koşusu gerekir (`train.py --optimizer muon`). fp16 + GradScaler yolu kodda var, GPU'da henüz çalıştırılmadı.

Uygulama: `jifraf12b/muon.py` (gövde 2B matrisleri Muon, gömme/norm/router AdamW; Moonshot ölçeği sayesinde aynı lr ve takvim), `model.py` MTPModule (DeepSeek-V3 tarzı, derinlik 1, yalnız eğitim sinyali, gövde parametre sayımına girmez), `train.py --optimizer/--mtp-weight/--schedule/--cooldown-data`. Dondurulmuş mimari değişmedi.

### 8b. Önbellekte küçük biçim (int8 üçlü kod, 1 bayt/ağırlık) (2026-11-15)

`PagedExperts(..., store="int8")`: önbellekteki uzman float32 yerine int8 kod + satır ölçeği olarak durur, kullanımda float'a çevrilir. Test 5/5, kayıp yine birebir aynı (4,285653). Sonuç `runs/sayfalama/sayfalama_sonuc_int8.json`.

| Önbellek | Önbellek MB (float32 → int8) | RSS MB (float32 → int8) | tok/s (float32 → int8) |
| --- | --- | --- | --- |
| %100 | 85 → 20,7 | 709 → 649 | 89 → ölçüm geçersiz |
| %50 | 42 → 10,3 | 665 → 633 | 62 → 75 |
| %25 | 21 → 5,2 | 646 → 629 | 52 → 60 |
| %15 | 13 → 3,1 | 637 → 626 | 45 → 53 |

Not: %100 satırındaki int8 hızı (1,8 tok/s) aynı anda başka bir iş CPU'yu kullandığı için geçersiz; hız sütunu genel olarak gürültülü, tekrar ölçülmeli. Kesin olan: önbellek belleği 4 kat küçüldü, doğruluk değişmedi, hız kaybı görülmedi. Bir sonraki adım gerçek 2 bit paketli çarpım (C/SIMD çekirdek), bu Python'da yapılamaz.

## 10. Öğrenme hızı takvimi ve kaliteli veriyle soğutma, 80M (2026-11-15)

Düzen 9. bölümle aynı (Muon, lr 6e-4, 1000 adım). WSD: ısınma 100 adım, sabit, son %20'de doğrusal iniş (tepe değerin 0,1'ine). Soğutma kolunda son %20 adım yalnız yüksek kaliteli alt kümeden örneklenir. İki ayrı sabit doğrulama kümesi (`experiments/val_olcum.py`, 40 x 8 x 256 token): olağan karışım ve yüksek kaliteli alt küme.

| Kol | Eğitim içi val (1000. adım) | Val, olağan karışım | Val, yüksek kaliteli küme |
|---|---|---|---|
| Muon + kosinüs | 5,021 | 5,187 | 5,916 |
| Muon + WSD | 4,913 | 5,084 | 5,803 |
| Muon + WSD + kaliteli veriyle soğutma | 5,099 | 5,212 | 5,727 |

Kalite puanı: `jifraf12b/data/quality_score.py` (kural tabanlı, 0..1: cümle uzunluğu, sözcük çeşitliliği, açıklayıcı bağlaçlar, tık tuzağı ve bağırma cezası). `scripts/hq_shards.py` kaynak başına en yüksek %30'u ayırdı: tr_wiki 12.678 belge / 8,3M token, tr_web 11.735 / 4,4M, en_edu 822 / 2,1M (`faz1mini/shards_hq`, özet `hq_ozet.json`).

Yorum:
1. **WSD kosinüsten iyi:** iki doğrulama kümesinde de ~0,10 daha düşük kayıp. Kısa koşuda kosinüs öğrenme hızını erken düşürdüğü için bu fark uzun koşuda küçülebilir; Kaggle doğrulamasına WSD kolu da eklenmeli. WSD ayrıca "sürüm güncellemesi" büyüme fikrine uyar: sabit bölümden kontrol noktası alıp devam etmek kolaydır.
2. **Soğutma için kanıt yok:** kaliteli kümede kayıp 0,08 düştü ama olağan karışımda 0,13 arttı. Bu, kalitenin değil dağılım kaymasının ölçümüdür (soğutma kümesinde kod ve matematik yok). Gerçek karar için karışımdan bağımsız bir sınav (ortak benchmark) gerekir.
3. **Puanlayıcı doğrulanmadı:** kural tabanlı ilk sürüm, insan ya da LLM etiketiyle karşılaştırılmadı. FineWeb-Edu tarzı gerçek sınıflandırıcı için etiketli örneklem lazım (öğretmen model ya da elle ~1000 belge).

## 11. Deney I: yönlendirme yerelliği (Kaggle, 2026-11-15)

Kaggle newaff/notebook62c3047c58 sürüm 1 (defter `kaggle/jifraf12b_faz2a_deney_I_kaggle.ipynb`), proto80m, 2 bit uzman, her kol 3000 adım, aynı veri. Günlükten okundu.

| Kol | val kaybı | Fark | Trafiğin %90'ı için gereken uzman oranı (code / en_edu / math / tr_web / tr_wiki) |
| --- | --- | --- | --- |
| kontrol (yerellik yok) | 4,632 | - | %28,7 / 35,3 / 34,8 / 35,6 / 35,7 |
| yerellik 0,05 | 4,716 | +0,084 | %21,3 / 25,1 / 25,6 / 26,4 / 26,3 |
| yerellik 0,2 | 4,755 | +0,123 | %10,5 / 12,1 / 11,6 / 12,0 / 11,0 |

Yorum: yerellik kaybı işe yarıyor ve güçlü; 0,2 katsayıyla gereken uzman oranı %35'ten %11-12'ye iniyor (hedef ≤ %35 fazlasıyla tutuyor). Bedeli: kayıp artışı +0,08 ve +0,12, hedef olan +0,02'nin üstünde. Çekinceler: yalnız 3000 adım (model henüz erken, kayıp 4,6), tek tohum; ölü uzman sayısı bu okumada kontrol edilmedi (ozet_i.json Output'ta). Sıradaki: daha küçük katsayılar (0,01-0,02) ve katsayıyı eğitim sonuna doğru artıran takvim, daha uzun koşuda; sayfalama ölçümünü yerellikli kontrol noktasıyla tekrarlamak.

## 12. Kaggle uzun doğrulama: AdamW / Muon / Muon+WSD / Muon+WSD+yerellik (2026-11-16)

Kaggle newaff/notebook5aec896158 sürüm 2 (defter `kaggle/jifraf12b_faz2a_uzun_dogrulama_kaggle.ipynb`, betik `scripts/kaggle_uzun.py`), 2xT4, proto80m, taban duyarlık (QAT yok), 6000 adım, batch 12 x 512 token (37M token), lr 6e-4, aynı veri/tohum/doğrulama pencereleri. İki tur, turda iki GPU eşzamanlı; toplam 5,5 saat (kol başına 125-130 dk). Günlükten okundu; ozet_uzun.json'ın kendisi okunmadı.

| Kol | Val kaybı (6000. adım) | Top-1 | Çıkış uyumu | Süre | %90 trafik için uzman oranı (code / en_edu / math / tr_web / tr_wiki) |
|---|---|---|---|---|---|
| AdamW (kosinüs) | 4,061 | 0,350 | 0,764 | 127 dk | %32,9 / 36,4 / 34,7 / 36,2 / 36,6 |
| Muon (kosinüs) | 3,834 | 0,375 | 0,750 | 130 dk | %31,5 / 35,4 / 33,9 / 34,9 / 34,9 |
| Muon + WSD | 3,804 | 0,374 | 0,746 | 125 dk | %32,7 / 36,4 / 34,5 / 36,1 / 35,4 |
| Muon + WSD + yerellik 0,02 (%30'dan artan) | 3,803 | 0,375 | - | 128 dk | %30,9 / 35,0 / 32,8 / 34,5 / 34,4 |

Yorum (tek tohum, 6000 adım, 80M):
1. **Muon, GPU'da da net kazandı:** aynı adımda -0,227 (4,061 → 3,834), CPU'daki -0,29 ile aynı yönde. **T4'te adım maliyeti yalnız ~%2** (130 dk / 127 dk); CPU'daki %30 yavaşlama GPU'da yok. Muon kararı için eşik geçildi.
2. **WSD ek -0,030** (3,834 → 3,804). CPU'daki -0,10'dan küçük ama aynı yönde; varsayılan takvim olarak kalabilir.
3. **Yerellik 0,02 (artan takvim) bedelsiz ama kazançsız:** kayıp farkı -0,001 (gürültü), uzman oranı yalnız ~%0,5-2 puan düştü. Deney I'deki sabit 0,05 (%35 → %25, +0,084) ile karşılaştırınca: 0,02 ve geç başlama, yerelliği ortaya çıkarmaya yetmiyor. Sonraki deneme: 0,05 ve 0,1 katsayıyı aynı artan takvimle, Muon+WSD üstünde.
4. Çekinceler: tek tohum; kollar arası fark gürültü sınırının (~0,01-0,02, ölçülmedi) üstünde yalnız Muon-AdamW; Muon+WSD'nin yerellik koluna göre farkı gürültü. Çıkış uyumu AdamW'de biraz yüksek (0,764 / 0,750 / 0,746). Planlanan hız ölçümü 6759 tok/s (kol başına 91 dk) çıktı, gerçek 125-130 dk (değerlendirme ve bellek ölçümü payı).

Karar önerisi (K1, 8 Aralık): optimizer Muon, takvim WSD. Yerellik katsayısı ve 2-bit kararı açık.

## 13. Yerellik katsayısı taraması: 0,05 ve 0,1, Muon+WSD üstünde (Kaggle, 2026-11-16)

Kaggle newaff/notebook43d65ee258 sürüm 2 (defter `kaggle/jifraf12b_faz2a_yerellik_tarama_kaggle.ipynb`, `scripts/kaggle_uzun.py --loc-arms 0.05,0.1`), 2xT4, iki kol tek turda eşzamanlı, 6000 adım, batch 12 x 512, katsayı eğitimin %30'undan sona doğru doğrusal artıyor. Toplam 3,4 saat (veri hazırlığı 70 dk dahil, eğitim 128-130 dk). Günlükten okundu.

**Çekince:** bu koşuda veri ve tokenizer sıfırdan yeniden üretildi (önceki koşunun verisi bağlanamadı); kaynaklar aynı ama örneklem birebir aynı olmayabilir. Bu yüzden Muon+WSD referansıyla (3,804) kayıp farkı yaklaşık okunmalı.

| Kol | Val kaybı | Referansa fark | Top-1 | Çıkış uyumu | %90 trafik için uzman oranı (code / en_edu / math / tr_web / tr_wiki), ort. |
|---|---|---|---|---|---|
| Muon+WSD (referans) | 3,804 | - | 0,374 | 0,746 | %32,7 / 36,4 / 34,5 / 36,1 / 35,4, ort. %35,0 |
| yerellik 0,02 | 3,803 | -0,001 | 0,375 | - | ort. %34,3 |
| yerellik 0,05 | 3,832 | +0,028 | 0,371 | 0,742 | %27,6 / 31,6 / 28,5 / 31,7 / 32,0, ort. %30,3 |
| yerellik 0,1 | 3,839 | +0,035 | 0,370 | 0,744 | %25,1 / 29,6 / 26,0 / 28,8 / 29,7, ort. %27,8 |

Yorum (tek tohum, 80M):
1. **Yerellik artık görünüyor ama zayıf:** 0,05 ile pencere uzman oranı %35 → %30, 0,1 ile %28; bedel +0,03 ile +0,035. İkisi de hedef kayıp artışının (+0,02) hafifçe üstünde.
2. Eğri 0,05'ten 0,1'e yassılaşıyor: katsayıyı ikiye katlamak yalnız ~2,5 puan daha düşürdü ve kayıp bedeli +0,007 arttı. Sabit 0,05 ile Deney I (3000 adım, %25, +0,084) daha güçlü yerellik veriyordu ama ~3 kat bedelle; artan takvim bedeli düşürüyor, etkiyi de düşürüyor.
3. Selfspec: çıkış kabulü 0,1 kolunda 0,8 (tahmini hız 1,8x), 0,05'te 0,625 (1,49x); küçük örneklem, gürültü olabilir.
4. Sayfalama için hedef (%90 trafik ≤ %35 uzman) 0,05 ile zaten tutuyor; bedel +0,028. Ölü uzman sayısı ve ağırlıkların QAT ile etkileşimi bu okumada kontrol edilmedi.

Karar önerisi (K1, 8 Aralık): optimizer Muon, takvim WSD. Yerellik: ya kapalı (bellek hedefi sayfalamasız karşılanıyorsa) ya 0,05 artan takvim (+0,03 kayıp bedeliyle %30 uzman). Patron'un kararı; 500M'de ölçekle birlikte yeniden denenebilir.

## 14. Dış inceleme: Edge0 (SSD'den uzman akıtma) ve bize uyan fikirler (2026-11-16)

Kaynak: github.com/Edge0-AI/Edge0 (Apache-2.0), makale arXiv 2609.18063 ("The Other Half of the Memory Wall", depoda `paper/main.pdf`), `docs/prerouter.md`, `docs/moe.md`, `docs/models/edge0-145b.md`, `edge0-strata/docs`. **Yalnız fikir incelemesi; kod kopyalanmadı.** Edge0 bir çıkarım çerçevesi: hazır modelleri (Qwen, Ling) alıp 4 bite indiriyor, sonradan yönlendirme tahmini ve LoRA ile kaliteyi geri topluyor. Eğitim kodu yok. Rakamlar onların kendi ölçümü, biz doğrulamadık.

**Onların ana bulguları (makaleden):**
- 35B MoE (40 katman x 256 uzman, K=4, int4) 24 GB Mac'te 2,9 GiB etkin bellekle ~20 tok/s; aynı ağırlıklar tamamen bellekte 18,2 GiB ve 3,9 tok/s. Yani sığmayan modelde akıtmak, sığdırmaya çalışmaktan hızlı.
- **Önden yönlendirici (prerouter):** N. katmana bağlı küçük bir başlık (fc1, gelu, fc2 + bir sonraki katmanın router'ıyla başlatılan doğrusal yol), t tokenında N+1. katmanın t+1'deki yönlendirmesini tahmin ediyor. Girdi: gizli durum + bu tokenın ve önceki tokenın seçilen uzmanları (one-hot). Tahmin **yönlendirmenin kendisi** olarak kullanılıyor; yüklenen küme = kullanılan küme, hiçbir şey düşmüyor. Kazanç: sığmayan makinede kod çözme +%80-84.
- Bir katman öncesinden (aynı token) tahmin işe yaramamış: katman başına eşitleme maliyeti, gizlediği yüklemeden büyük. Bir token önceden tahmin şart.
- Kazanç bayt azaltmaktan değil gecikmeyi gizlemekten geliyor: okunan bayt aynı ya da %16 fazla. Komşu tokenlar bir katmanın uzman kümesinde yalnız ~1/4 örtüşüyor, yani önyüklenen uzmanların çoğu bir kez kullanılıyor.
- Kalite bedeli uzun akıl yürütmede birikiyor (AIME -6 / -10 puan); bunu "öğrenci yolunda" eğitilen, birleştirilmeyen LoRA ile kısmen geri alıyorlar.
- **Birleştirilmemiş LoRA:** LoRA farkı (RMS ~1e-3) 4 bit adımından küçük; birleştirip yeniden nicemlenince etkinin çoğu siliniyor (logitte %18 kalıyor). Ayrı paralel dal olarak tutmak neredeyse bedava.
- **Önbelleğe göre yönlendirme** (edge0-strata, `STRATA_ROUTE_PRIOR`, eğitimsiz): zaten VRAM'de olan uzmanın logitine sabit bir bonus (λ). 12 GB kartta +%15-37 hız; λ=1,5'te kalite kaybı gürültü içinde, λ=2,0'de kod/kopya hataları.
- **Gizli (latent) MoE** (145B/120B): uzman girdisi 2560 → ℓ (1792/1280) boyuta indiriliyor, uzmanlar ℓ'de çalışıyor, ortak D/U izdüşümü katman başına paylaşılıyor. Uzman kaydı sabit ve küçük (1,2-1,6 MB), önbellekte çok uzman tutuluyor.
- Diğer: katman başına bitişik uzman yerleşimi (önceden doldurmada tüm katman tek okumada), statik "sıcak uzman profili" ile yerleşim, VRAM ve RAM önbelleklerinde aynı uzmanı iki kez tutmamak, KV int8, MTP katmanı taslak olarak, aynı oturumda dönüşümlü A/B ve medyan ile hız ölçümü (tek atış ±%40 sapıyormuş).

**12B için aritmetik (bizim rakamlar):** bir uzman 3 x 2560 x 1104 = 8,48M ağırlık, 2 bit paketli ~2,3 MB. Token başına 20 MoE katmanı x 4 = 80 uzman; hepsi soğuksa ~184 MB/token. NVMe (~3 GB/s) ile ~60 ms/token (≤16 tok/s tavan), PCIe 4.0 RAM→VRAM (~20 GB/s) ile ~9 ms. Tüm uzman havuzu 2 bitte ~2,9 GB, yani **8 GB RAM'li makinede 12B'nin uzmanları zaten tamamen RAM'e sığar**; SSD katmanı yalnız 4 GB hedefi ve 24B/48B için gerekir. Edge0'ın kendi uyarısı da bu: önden yükleme kazancı sıcak önbellekte ve hızlı depolamada küçülür.

**Bize uyanlar (öncelik sırasıyla):**

| # | Fikir | Neden uyar | Önerilen ilk adım |
|---|---|---|---|
| E1 | Önbelleğe göre yönlendirme (λ bonusu) | Yerellik kaybının (K2) eğitimsiz, çıkarım anı karşılığı; `paged.py` LRU'su hazır. Ucuz, geri alınabilir. | `PagedExperts`'e λ ekle; proto_cpu/proto80m kontrol noktasıyla λ = 0 / 0,5 / 1 / 1,5 için val kaybı + isabet oranı + tok/s. Yerellikli (0,05) ve yerelliksiz kontrol noktasında ayrı. |
| E2 | Önden yönlendirme, ama **eğitimin içinde** | Edge0 bunu hazır modele sonradan takıp LoRA ile onarıyor; biz sıfırdan eğittiğimiz için kaydırılmış yönlendirmeyi baştan modelin parçası yapabiliriz (öğrenci-öğretmen boşluğu olmaz). Yerellik tahmini kolaylaştırır: komşu tokenlar aynı uzmanları seçtikçe tahmin isabeti ve yeniden kullanım artar. İkisi birbirini tamamlar: yerellik baytı azaltır, önden tahmin kalan gecikmeyi gizler. | (a) Ucuz: donmuş proto80m üstünde katman başına küçük başlık eğit, "N+1. katman, t+1, top-4 geri çağırma"yı ölç (yerellikli ve yerelliksiz). (b) Sonra: 80M'de bir kol, katman ≥5 router'ı bir önceki tokenın N-1. katman durumundan seçer; kayıp bedeli ≤ +0,02 mi? |
| E3 | Taslakla blok önyükleme (bizim özgün uzantı) | Self-spec taslağı 0..8. katmanları k token için zaten çalıştırıyor. Bu gizli durumlardan 9..23. katmanların k+1 tokenlık uzman birleşimini tek seferde tahmin edip doğrulama başlamadan yüklemek mümkün. Edge0 yol haritasında "blok başına bir tahmin" diye aynı yöne bakıyor, henüz yapmamış. | E2(a) başlıkları varsa ek maliyetsiz ölçülür: taslak bloğu için tahmin edilen birleşim / gerçek birleşim geri çağırması. |
| E4 | Birleştirilmemiş LoRA (2 bit taban üstünde) | JIFRAF'a özel ince ayarlar (karar başlığı, alan uyarlaması) 2 bit tabanda birleştirilirse etkisi silinir; 2 bitte adım 4 bitten de kaba, sorun daha büyük. | Kural olarak yaz: ince ayarlar ayrı dosya, paralel dal; routed uzmanlara LoRA yok (Edge0 da koymuyor, uzmanlar değiştirilebilir kalsın). |
| E5 | Disk yerleşimi ve yerleşim profili | `experts.pak` zaten paketli; katman-bitişik düzen, sabit boy uzman kaydı (4 KB hizalı), önceden doldurmada katman başına tek okuma, sıcak uzman profili (bizim %90 trafik ölçümünden), VRAM/RAM'de çift kopya yok. | Faz 4 çekirdek işine not; şimdi kod gerekmez. |
| E6 | Ölçüm yöntemi | Bizim int8 hız ölçümü gürültüden geçersiz kalmıştı (bölüm 8b). | Hız karşılaştırmaları: aynı oturum, kolların sırası dönüşümlü, ≥3 tur medyan, aynı token dizisi. |

**Uymayanlar ya da şimdilik değil:**
- **Gizli (latent) MoE:** cazip (uzman kaydı yarıya iner; tek grup D/U katman başına ~6,6M ağırlık, bir uzmandan az; aynı bellekte 128 uzman top-8 mümkün) ama omurgayı değiştirir ve Edge0 kalite bedelini ayrıca göstermiyor (modeller hazır tabandan türetilmiş). 500M ablasyon listesine aday; 12B dondurulmuş omurgaya girmez.
- **Sonradan onarım hattı** (fp16 öğretmen, 4 bit taban, kurtarma LoRA'sı, politika-içi damıtma): hazır model kullananın sorunu. Biz QAT ile "neyse onu eğit" diyoruz; Edge0'ın 145B'yi "doğal 4 bit eğitilmiş" sunması da bu yönü doğruluyor.
- **512 uzman K=10, hibrit doğrusal dikkat (GDN), 51B'lik n-gram gömme tablosu (PLE), hiper-bağlantılar:** büyük ölçek ve farklı omurga. N-gram tablosu Türkçe ekler için ilginç bir araştırma kolu olabilir ama bellek hedefimize ters (tabloyu da bir yerde tutmak gerekir).
- **MTP taslak katmanı:** bizde MTP 80M'de fayda vermedi (bölüm 9); self-spec erken çıkışı ek parametresiz. Değişiklik önerilmez.
- **K'yı düşürüp yeniden eğitmek** (onlarda K=8 → 4 hızı ikiye katladı): biz zaten top-4'teyiz. Çıkarımda top-3 denemesi E1 ölçümüne bir satır olarak eklenebilir.

**Lisans:** Edge0 Apache-2.0, edge0-strata MIT (Strata çatalı). Fikirler serbest; kod alınırsa NOTICE ve lisans metni korunmalı. Bu bölüm yalnız fikirleri anlatır.

**Önerilen sıra (karar Patron'un):** E1 (CPU'da, birkaç saat, yerel kontrol noktasıyla) → E2(a) (CPU ya da Kaggle, küçük başlık eğitimi) → E2(b)/E3 sonuca göre. Hepsi K1 kararlarını (Muon, WSD) etkilemez; yerellik kararına (bölüm 13) veri sağlar: E1/E2 yerelliğin değerini artırırsa 0,05 artan takvim lehine bir kanıt olur.

### 14b. E1 ölçümü: önbelleğe göre yönlendirme, proto_cpu (2026-11-16)

Kod: `model.py` içinde `FineGrainedMoE.route_bonus` (yalnız çıkarım, varsayılan kapalı; bonus router logitine eklenir, yalnız seçimi etkiler, kapı ağırlıkları bonussuz skordan). Betik `experiments/onbellek_yonlendirme.py`, sonuç `runs/onbellek_yonlendirme/onbellek_yonlendirme.json`. Testler 17/17 (test_data hariç; `datasketch` kurulu değil).
Düzen: proto_cpu kontrol noktası (yerellik yok, tam duyarlık), token token üretim, 5 alan x 4 pencere x 512 token = 10.240 token her kolda, aynı tokenlar (eşli). Katman x uzman üstünde küresel LRU önbellek benzetimi, her pencere soğuk başlar. 6 MoE katmanı x 4 = token başına 24 uzman çağrısı.

| Önbellek | λ | Kayıp farkı | İsabet | Kaçan uzman / token | 12B'ye ölçekli okuma (MB/token) | Çıktı argmax uyumu |
|---|---|---|---|---|---|---|
| %50 | 0 | - (3,040) | 0,74 | 6,3 | 48 | 1,00 |
| %50 | 0,5 | +0,001 | 0,86 | 3,3 | 25 | 0,97 |
| %50 | 1 | +0,006 | 0,93 | 1,7 | 13 | 0,95 |
| %50 | 1,5 | +0,011 | 0,97 | 0,8 | 6 | 0,93 |
| %25 | 0 | - | 0,47 | 12,7 | 97 | 1,00 |
| %25 | 0,5 | +0,001 | 0,62 | 9,1 | 70 | 0,96 |
| %25 | 1 | +0,006 | 0,75 | 6,0 | 46 | 0,94 |
| %25 | 1,5 | +0,018 | 0,85 | 3,6 | 28 | 0,92 |
| %25 | 2 | +0,034 | 0,91 | 2,1 | 16 | 0,89 |
| %15 | 0 | - | 0,34 | 15,9 | 122 | 1,00 |
| %15 | 0,5 | +0,002 | 0,46 | 13,0 | 100 | 0,96 |
| %15 | 1 | +0,005 | 0,57 | 10,3 | 79 | 0,94 |
| %15 | 1,5 | +0,012 | 0,67 | 7,8 | 60 | 0,92 |
| %15 | 2 | +0,027 | 0,76 | 5,8 | 44 | 0,90 |

(λ = 0,25 ve 3 satırları JSON'da: 0,25 bedelsiz ama etkisi küçük; 3'te kayıp +0,07 / +0,10, kabul edilemez. %15 x λ=3 kolu süre sınırında kesildi. "12B'ye ölçekli" sütunu: kaçan oran x 80 uzman x 2,3 MB, yalnız kaba fikir verir.)

Okuma:
1. **λ = 1 tatlı nokta:** her önbellek boyutunda kayıp bedeli ~+0,006 (hedefimiz +0,02'nin çok altında), kaçan uzman sayısı %35-75 azalıyor (%25 önbellekte 12,7 → 6,0, yani diskten/PCIe'den okunan bayt yarıya iniyor). λ = 1,5 de hedef içinde (+0,011-0,018) ve okumayı üçte bire indiriyor. λ ≥ 2'de bedel hızla büyüyor; edge0-strata'nın "2,0'de hatalar" gözlemiyle aynı yön.
2. **Bu yerellik kaybından ucuz:** bölüm 13'te yerellik 0,05 pencere uzman oranını %35 → %30'a indirmek için +0,028 ödedi; λ = 1 eğitimsiz, +0,006 ile isabeti %47 → %75'e çıkarıyor (%25 önbellek). İkisi birlikte de kullanılabilir.
3. **Çıktı değişir:** λ = 1'de tokenların ~%6'sında en olası sonraki token farklı, uzman seçimlerinin ~%20-27'si değişiyor. Kayıp neredeyse aynı olduğu için "farklı ama eşit kalitede" yorumu mümkün, ama uzun akıl yürütme ve kod görevlerinde ayrıca sınanmalı (Edge0'ın kalite kaybı da orada birikiyordu). Self-spec için not: taslak ve doğrulama aynı bonusla çalışmalı, yoksa kabul oranı düşer.
4. **Çekinceler:** küçük model (40M, 32 uzman), yerelliksiz kontrol noktası, tek ölçüm; veriler eğitim shard'larından (kayıp 3,04, val 3,44 değil), yani kesin kalite değil göreli karşılaştırma. Hız ölçülmedi: Python'daki açma maliyeti 12B çekirdeğini temsil etmez, bu yüzden ölçüt "kaçan uzman / token" alındı.

Öneri (karar Patron'un): çıkarım motorunda λ ayarı olarak tut, varsayılan önbellek küçükken 1, önbellek tüm uzmanları tutuyorsa 0 (bonusun anlamı yok). Sonraki doğrulama: proto80m yerellikli (0,05) kontrol noktasıyla aynı ölçüm ve bir kod/akıl yürütme görev seti.

## 14b. E2(a): önden yönlendirme, donmuş model üstünde (CPU, 2026-11-16)

Betik `experiments/onden_yonlendirme.py`, sonuç `runs/onden_yonlendirme/onden_yonlendirme.json`. Kontrol noktası proto_cpu (12.000 adım, 32 uzman top-4, 6 MoE katmanı). Eğitim 60 pencere x 512 token (30.720 token), test ayrı 20 pencere (10.240 token), alan başına eşit. Başlık: Edge0 tarzı küçük MLP (gizli 256) + L'nin router'ıyla başlatılan doğrusal yol; girdi = t'de L bloğunun girişi + t'nin L ve L-1'deki uzmanları (çoklu-sıcak); BCE, 3000 adım, katman başına ~20 sn CPU.

Ölçüt: t+1 tokenının L katmanındaki 4 uzmanından kaçı tahmin kümesinde (geri çağırma). top-k = 4 uzman önden yüklenir, top-2k = 8.

| Kol | top-4 geri çağırma | top-8 geri çağırma |
|---|---|---|
| tekrar (t'nin uzmanları t+1'de de kullanılır, eğitimsiz) | 0,342 | 0,517 |
| router0 (L'nin router'ı, t'nin L girişine, eğitimsiz) | 0,310 | 0,477 |
| **önden başlık (t → t+1)** | **0,487** | **0,670** |
| aynı token, bir katman önceden (karşılaştırma) | 0,809 | 0,961 |

Katmanlara göre başlık top-4: L2 0,563 / L3 0,424 / L4 0,463 / L5 0,504 / L6 0,498 / L7 0,472.

Yorum (tek kontrol noktası, küçük model, tek tohum):
1. Komşu tokenların uzman örtüşmesi ~1/3 (Edge0'ın ~1/4'üne yakın). Küçük bir başlık bunu **%34'ten %49'a**, 8 uzman yüklenirse **%67'ye** çıkarıyor. Yani bir token önceden yüklenen 4 uzmanın yarısı isabet ediyor.
2. Aynı token için bir katman önceden tahmin çok daha kolay (%81 / %96) ama Edge0'a göre katman başına eşitleme maliyeti kazancı yiyor; 12B'de RAM'den yüklemede (bölüm 14 aritmetiği, ~9 ms/token) bu yol yeniden değerlendirilebilir.
3. Başlık artık sıfırdan başladığı ve doğrusal yolu router'dan geldiği için, eğitimsiz router0'dan %31 → %49 kazanç tamamen öğrenilmiş.
4. Bu ölçüm yerelliksiz modelde. Yerellikli (0,05) kontrol noktası elimizde yok (Kaggle'da kaldı); E2(b) (önden yönlendirmeyi eğitimin parçası yapmak) için ilk sinyal olumlu.

Sonraki (karar Patron'un): K1 koşusunun 2 bit kontrol noktası gelince aynı ölçümü 80M'de tekrarla; ardından E3 (self-spec taslağından blok önyükleme) aynı başlıklarla ölçülebilir.

## 14c. E3: self-spec taslağından blok önyükleme (CPU, 2026-11-17)

Betik `experiments/blok_onyukleme.py`, sonuç `runs/blok_onyukleme/blok_onyukleme.json`. Aynı proto_cpu kontrol noktası ve aynı veri bölmesi (14b). Taslak 0..2. katmanları çalıştırır (exit_layer 3); taslak çıkışı h_E'den, doğrulamadan ÖNCE derin MoE katmanlarının (L3..L7) k tokenlık blok için kullanacağı uzmanların birleşimi tahmin edilir. Öğretmen zorlamalı (taslak tokenları = gerçek tokenlar; kabul edilen taslakta birebir doğru, reddedilende iyimser).

| Blok (taslak token) | Token başına yüklenen | Ort. yüklenen uzman (32'den) | Gerçek birleşim | Geri çağırma: router0 / başlık |
|---|---|---|---|---|
| 1 | 4 | 4 | 4 | 0,734 / 0,748 |
| 1 | 8 | 8 | 4 | 0,913 / 0,917 |
| 4 | 4 | ~11 | ~10,7 | 0,788 / 0,809 |
| 4 | 8 | ~18,7 | ~10,7 | 0,946 / 0,956 |
| 8 | 4 | ~16,5 | ~16,3 | 0,825 / 0,850 |

Katmana göre (blok 4, token başına 8): L3 0,989 / L4 0,970 / L5 0,950 / L6 0,937 / L7 0,933.

Yorum (tek kontrol noktası, 32 uzmanlı küçük model):
1. **Taslağın sığ gizli durumu derin katmanların uzmanlarını iyi biliyor:** eğitimsiz router bile token başına %73; 4 tokenlık blokta token başına 8 aday yüklenirse birleşimin **%95'i** önceden elde. Önden yönlendirmeden (14b, bir token önceden %49) çok daha kolay, çünkü burada aynı tokenların derin katmanı tahmin ediliyor ve taslak hesabı zaten yapılıyor (ek maliyet yalnız router çarpımı).
2. Bedel: 4 tokenlık blokta ~10,7 uzman gerekirken ~18,7 yükleniyor (%75 fazla bayt). 32 uzmanlı modelde bu katmanın yarısından fazlası; 64 uzmanlı 12B'de oran daha iyi olmalı (ölçülmedi).
3. Küçük başlık yalnız +1-2 puan ekliyor; demek ki önyükleme için ek parametre gerekmez, derin katmanların kendi router'ları h_E'ye uygulanınca yetiyor. Bu, 12B çalışma zamanına (paged.py) eğitimsiz eklenebilecek ucuz bir yol.
4. Sonraki: 80M (64 uzman) kontrol noktasıyla tekrar (K1 bitince), taslak reddi durumunda gerçek kabul oranıyla (selfspec ~%60-76) iyimserliğin düzeltilmesi, `paged.py`'de ölçülen gerçek isabet/hız.

## 14d. Gruplu uzman çekirdeği (2026-11-17)

`jifraf12b/moe_grouped.py`, `train.py --moe-impl grouped` (varsayılan hâlâ `loop`). Uzman başına Python döngüsü yerine atamalar uzmana göre sıralanıp (E, C, D) dolgulu tampona yazılıyor, w1/w3/w2 yığınlarıyla üç bmm. Parametreler aynı (kontrol noktaları iki yolla da yüklenir). Doğrulama (proto80m, CPU): kayıp birebir aynı, en büyük gradyan farkı ~1e-7; QAT 2/3 bit ve üçlü ile de aynı; mevcut testler geçiyor. CPU'da adım 3,86 → 3,36 sn (-%13). GPU hızı ölçülmedi: K1 bittikten sonraki ilk Kaggle oturumunda kısa bir A/B (aynı oturum, dönüşümlü, E6 yöntemi) ile ölçülecek; kazanç varsa varsayılan yapılır.

**Düzeltme (17 Kas, Kaggle T4):** ilk GPU denemelerinde (hız A/B ve E2b) gruplu çekirdek bellek taşmasıyla durdu ("CUDA out of memory, 750 MiB"): eğitim başında yönlendirme birkaç uzmanda toplanınca tampon C = en kalabalık uzman ≈ N oluyordu ve (E, C, D) tamponu 64 kat dolgu demekti. Çözüm: dolgu sınırlı (C ≤ 2 x ortalama atama), sınırı aşan "ağır" uzmanlar ayrı tek mm ile hesaplanıyor; bellek atama sayısının en çok ~2 katı. Döngüyle fark ≤ 1e-7 (çarpık yönlendirmeyle sınandı), testler geçti. Döngü kolu ilk turda 4.813 tok/s ölçtü (T4, proto80m, 2 bit, batch 12 x 512). Defterler yamalı hücreyle yeniden başlatıldı.

**T4 sonucu (17 Kas, Kaggle notebookb527f3fe7a sürüm 3):** proto80m, uzman 2 bit QAT, Muon+WSD, batch 12 x 512, 201 adım x 3 tur dönüşümlü: döngü 4.774 / 4.760 / 4.761 tok/s, gruplu 8.457 / 8.466 / 8.483 tok/s. Medyan **gruplu / döngü = 1,78x**. Sonuç aynı olduğundan (fark ≤ 1e-7) uzun koşular bundan sonra `--moe-impl grouped` ile: K1 boyutunda 16.000 adımlık koşu ~7,7 saat yerine ~4,3 saat sürer.

### 14c. E1 doğrulaması: yerellikli proto80m ve kopya görevi (CPU, 2026-11-17)

Amaç: 14b'deki (proto_cpu) sonucun daha büyük, yerellikle eğitilmiş modelde ve "kopya/kod hatası" riskinde tutup tutmadığını görmek (edge0-strata λ=2'de kod/kopya hatası bildirmişti).
Eğitim: proto80m (92,6M, 10 MoE katmanı x 64 uzman, top-4), Muon + WSD, 1000 adım, batch 8 x 256 (2M token), tek tohum, iki kol: kontrol ve yerellik 0,05 (sabit). Koşucu `experiments/e1_proto80m_kos.sh`, günlükler `runs/onbellek_yonlendirme/egitim_*`. Val kaybı: kontrol 4,898, yerellik 4,907 (+0,009). Kontrol noktaları kalıcı klasöre konmadı (800 MB'lık), yeniden üretmek ~3,5 saat CPU.
Ölçüm: `experiments/onbellek_yonlendirme.py --kopya 3`, 5 alan x 2 pencere x 512 token (5120 token) + kopya görevi (kod ve Türkçe wiki, her biri 3 parça x 128 token, ikinci kopyada sonraki token isabeti). Sonuçlar `runs/onbellek_yonlendirme/proto80m_*.json`. Token başına 40 uzman çağrısı.

| Model | Önbellek | λ | Kayıp farkı | İsabet | Kaçan uzman / token | Kopya isabeti kod / TR | Argmax uyumu |
|---|---|---|---|---|---|---|---|
| kontrol | %25 | 0 | - (4,457) | 0,64 | 14,4 | 0,346 / 0,185 | 1,00 |
| kontrol | %25 | 1 | +0,002 | 0,93 | 2,8 | 0,341 / 0,185 | 0,95 |
| kontrol | %25 | 2 | +0,009 | 0,99 | 0,5 | 0,339 / 0,190 | 0,93 |
| kontrol | %15 | 0 | - | 0,46 | 21,5 | 0,346 / 0,185 | 1,00 |
| kontrol | %15 | 1 | +0,002 | 0,83 | 6,7 | 0,341 / 0,185 | 0,95 |
| kontrol | %15 | 2 | +0,010 | 0,97 | 1,2 | 0,344 / 0,185 | 0,92 |
| yerellik 0,05 | %25 | 0 | - (4,469) | 0,69 | 12,5 | 0,339 / 0,177 | 1,00 |
| yerellik 0,05 | %25 | 0,5 | +0,001 | 0,92 | 3,3 | 0,341 / 0,177 | 0,95 |
| yerellik 0,05 | %25 | 1 | +0,004 | 0,98 | 1,0 | 0,339 / 0,172 | 0,94 |
| yerellik 0,05 | %15 | 0 | - | 0,50 | 19,9 | 0,339 / 0,177 | 1,00 |
| yerellik 0,05 | %15 | 0,5 | +0,001 | 0,79 | 8,4 | 0,344 / 0,182 | 0,96 |
| yerellik 0,05 | %15 | 1 | +0,004 | 0,92 | 3,2 | 0,344 / 0,174 | 0,94 |

(λ 0,5 ve 1,5 satırlarının tamamı JSON'da.)

Okuma:
1. **14b tutuyor, daha da güçlü:** 64 uzmanlı modelde λ=1'in bedeli yalnız +0,002-0,004, kaçan uzman %70-80 azalıyor (%15 önbellekte 21,5 → 6,7). λ=2 bile +0,010'da kalıyor. Bunun olası nedeni: uzman sayısı arttıkça birbirine yakın puanlı "yedek" uzman çoğalıyor. 12B de 64 uzmanlı, bu yüzden 80M sonucu proto_cpu'dan daha temsil edici.
2. **Yerellik ile birlikte çarpan etkisi var:** aynı λ'da yerellikli model daha çok isabet alıyor (%15 önbellek, λ=1: 0,92 vs 0,83; kaçan 3,2 vs 6,7, yani yarısı). λ=0,5 + yerellik, kontrol modelin λ=1 sonucunu geçiyor. Yerelliğin kendi bedeli bu kısa koşuda +0,009 (bölüm 13'teki uzun Kaggle koşusunda +0,028).
3. **Kopya görevinde bozulma görülmedi:** bütün λ'larda kod ve Türkçe kopya isabeti ±0,01 içinde (ölçüm gürültüsü ~±0,02). Ancak model zayıf (kopya isabeti kodda yalnız 0,34), yani bu test yalnız büyük bozulmaları yakalar; edge0-strata'nın büyük modelde gördüğü ince kopya hataları burada görünmeyebilir. Gerçek kod sınavı 500M+ modelle yapılmalı.
4. Çıktı değişimi 14b ile aynı düzeyde: λ=1'de tokenların ~%5-6'sında farklı en olası token.
5. Çekinceler: kısa eğitim (1000 adım), tek tohum, tek ölçüm; kayıplar eğitim karışımından alınan pencerelerde. Hız ölçülmedi, ölçüt kaçan uzman / token.

Öneri (karar Patron'un): λ'yı çıkarım motorunda ayar olarak tut, önbellek tüm uzmanları tutmuyorsa varsayılan 1. Bu sonuç "yerellik kapalı" K1 kararını değiştirmez ama yerelliğe bir artı ekler: sayfalama gerektiren hedeflerde (4 GB, 24B/48B) yerellik + λ birlikte okunan baytı kontrol modelin yarısına indiriyor. 500M basamağında yerellik yeniden tartışılırken bu tablo kullanılabilir.

## 14e. E2(b): önden yönlendirme eğitimin içinde, ilk deneme (CPU, 2026-11-17)

`--preroute` (config `preroute`): her MoE katmanında t tokenının uzmanları ve kapı ağırlıkları, aynı katmanın **t-1 konumundaki girdisinden** seçilir. Bu girdi t-1 o katmandan geçerken hazır olduğu için, t tokenı hesaplanmaya başlamadan önce bütün katmanlardaki uzmanları **kesin** bilinir: tahmin değil, yüklenen küme = kullanılan küme (Edge0'ın ölçtüğü %80 kod çözme kazancının kalite bedelsiz hali). Betik `experiments/e2b_cpu.sh`, günlükler `runs/e2b/`.

proto_cpu, 800 adım, batch 8 x 256, Muon+WSD, aynı veri/tohum (tek tohum):

| Kol | Val kaybı | Top-1 | Çıkış uyumu |
|---|---|---|---|
| kontrol | 4,573 | 0,352 | 0,819 |
| preroute (tüm MoE katmanları) | **4,556** | 0,354 | 0,790 |

Yorum: bu kısa koşuda önden yönlendirmenin **kayıp bedeli yok** (-0,018, gürültü sınırında; hedef ≤ +0,02). Uzman kendi tokenının gizli durumunu yine görüyor; yalnız seçim bir token önceden yapılıyor. Çıkış uyumu biraz düştü (0,819 → 0,790). Çekinceler: 800 adım çok kısa (model 4,6 kayıpta), tek tohum, CPU; uzun koşuda bedel açılabilir. KV önbellekli kod çözme de destekleniyor (LayerCache.mx; parça parça geçiş = tam geçiş testi ve self-spec = açgözlü üretim kontrolü geçti). Önerilen sonraki adım (karar Patron'un): Kaggle'da 6000 adım, 80M, Muon+WSD üstünde kontrol vs preroute eşli koşu; bedel ≤ +0,02 kalırsa 500M ablasyon listesine ve 12B adayına girer.

**GPU doğrulaması (Kaggle 2xT4, 18 Kas, notebook07406096b8 sürüm 4):** proto80m, 6000 adım, batch 12 x 512, Muon+WSD, gruplu çekirdek, aynı veri/tohum, iki kol eşzamanlı (67-69 dk eğitim, ~9.500 tok/s/kol).

| Kol | Val kaybı | Top-1 | Çıkış uyumu | %90 trafik uzman oranı, ort. |
|---|---|---|---|---|
| kontrol | 3,781 | 0,379 | 0,738 | %34,3 |
| preroute (tüm MoE katmanları) | 3,804 | 0,378 | 0,745 | %35,4 |
| fark | **+0,023** | -0,001 | +0,007 | +1,1 puan |

Val eğrisi (kontrol / preroute): 2000: 4,415 / 4,442 (+0,027) · 4000: 4,086 / 4,098 (+0,012) · 6000: 3,781 / 3,804 (+0,023).

Yorum (tek tohum): bedel **+0,023**, önerilen ölçütün (+0,02) hemen sınırında; CPU denemesindeki "bedelsiz" sonuç (-0,018) GPU'da uzun koşuda küçük bir bedele döndü. Top-1 ve çıkış uyumu değişmedi. Kazanç tarafı değişmedi: uzmanlar bir token önceden kesin biliniyor (tahmin değil), Edge0'ın ölçtüğü ~%80 kod çözme hızlanmasının kalite bedeli bu kadar. Seçenekler (karar Patron'un, K1 toplantısında): (a) kabul (+0,02 civarı bedel, tam önden yükleme), (b) yalnız derin katmanlarda preroute (sığ katmanlar normal; bedel muhtemelen düşer, önden yükleme kısmen), (c) 500M'de yeniden ölç (ölçekle bedel değişebilir). Not: gruplu çekirdekle bu koşu K1'in ~2,7 katı tok/s ile koştu.

## 15. K1 koşusu: Muon + WSD, yerellik kapalı, uzman 2 bit / 3 bit (Kaggle, 2026-11-17)

Kaggle newaff/notebook43d65ee258 (scriptVersionId 370435783, defter `kaggle/jifraf12b_k1_kaggle.ipynb`, `configs/k1.json`), 2xT4, iki kol eşzamanlı, proto80m, 16.000 adım, batch 12 x 512, lr 6e-4, aynı veri ve tohum; tek fark uzman QAT biti. Toplam 469 dk (veri ~75 dk + duman testi 2 dk + eğitim 464/467 dk), ~3.540 tok/s/kol, hatalı kol yok. Günlükten okundu.

| Kol | Val kaybı | Top-1 | Çıkış uyumu | %90 trafik için uzman oranı (code / en_edu / math / tr_web / tr_wiki), ort. |
|---|---|---|---|---|
| uzman 2 bit | 3,591 | 0,400 | 0,728 | %31,4 / 38,2 / 35,2 / 38,2 / 37,7, ort. %36,1 |
| uzman 3 bit | **3,523** | 0,408 | 0,722 | %30,3 / 37,5 / 34,3 / 36,4 / 36,0, ort. %34,9 |
| fark (2 bit - 3 bit) | **+0,068** | -0,008 | +0,006 | +1,2 puan |

Val eğrisi (adım: 2 bit / 3 bit): 2000: 4,548 / 4,493 · 4000: 4,160 / 4,115 · 6000: 4,030 / 3,981 · 8000: 3,955 / 3,906 · 10.000: 3,932 / 3,869 · 12.000: 3,888 / 3,827 · 14.000: 3,763 / 3,697 · 16.000: 3,591 / 3,523. Fark baştan sona 0,045-0,068 arasında, WSD sönümünde biraz açılıyor.

Yorum (tek tohum, 80M):
1. **Ölçüt 3 biti gösteriyor:** önceden yazılan öneri ölçütü "2 bit kaybı 3 bitin en çok +0,03 üstündeyse 2 bit kalır" idi; fark +0,068, ölçütün iki katından fazla ve eğri boyunca tutarlı, yani gürültü değil (risk tablosundaki "fark 0,02'den küçükse ikinci tohum" koşulu oluşmadı).
2. **Optimizer/takvim kazancı büyük:** sürüm 5 (AdamW, 16.000 adım) taban 3,697 / 2 bit 3,753 idi; Muon+WSD ile 2 bit 3,591 (-0,16), 3 bit 3,523. Muon+WSD'li 2 bit, AdamW'li QAT'sız tabandan bile 0,11 iyi.
3. Yerellik kapalıyken pencere uzman oranı %35-36 (6000 adımlık referansta %35,0); QAT biti bunu belirgin değiştirmiyor.
4. Bellek bedeli: 12B'de uzmanları 3 bit tutmak toplam hedefi ~4,4 GiB'e çıkarır (2 bitte ~3,6 GiB); 8 GB sınıfı cihaz hedefi yine tutuyor, 4 GB hedefi sayfalama ister.

Karar (K1, 8 Aralık, Patron'un): ölçüt uzman 3 biti öneriyor. Alternatif: 2 bit + ölçekle kaybın kapanıp kapanmadığını 500M'de yeniden ölçmek (büyük modellerde düşük bit bedeli genelde azalır; burada doğrulanmadı).

## 16. Dış inceleme: microsoft/BitNet ve bize uyan parçalar (CPU, 2026-11-18)

Depo (commit 0b341e5, Tem 2026): bitnet.cpp (llama.cpp çatalı; I2_S, TL1, TL2 CPU çekirdekleri), CUDA int8 x int2 çekirdeği, GGUF dönüştürücüler, BitNet b1.58 2B4T model kodu.

**Önemli bulgu:** bizim `fake_quant(bits=2)` aslında üçlü {-s, 0, +s} ve ölçeği satırın en büyük ağırlığından (absmax) alıyor; normal dağılımlı ağırlıkta bunların ~%90'ı sıfıra düşüyor. BitNet b1.58 aynı üçlüyü ortalama mutlak değerle (absmean) ölçekliyor, ağırlıkların ~%70'i sıfır dışı kalıyor. Kodda `bits=1.58` bu yöntemle zaten vardı ama QAT olarak hiç koşulmamıştı (yalnız PTQ ölçümünde). Paket boyutu ikisinde de aynı: 2 bit/ağırlık.

| BitNet parçası | Bize uyuyor mu | Ne yapıldı |
|---|---|---|
| absmean üçlü ağırlık (b1.58) | Evet, uzmanlara doğrudan | `paged.py` absmean ölçekle paketliyor (meta `scale`), 1.58 QAT modeli sayfalı = özgün |
| int8 aktivasyon, token başına absmax (W1.58A8) | Evet, CPU çekirdeği için | `--expert-act-bits 8` (`expert_act_bits`), döngü/gruplu/sayfalı yollar aynı sonucu verir |
| I2_S çekirdeği: işaretsiz kod (0/1/2) x int8, sonra `- sum(x)` | Evet; kod eşlememiz zaten aynı | `jifraf12b/i2kernel.py`: düz C, paket biçimi değişmedi, ilk kullanımda derlenir |
| TL1/TL2 arama tablosu çekirdekleri | Şimdilik hayır | Şekle özel kod üretimi, paket düzenini değiştirir; I2 yetmezse sonra |
| bitnet.cpp / GGUF hattı | Hayır (doğrudan) | Yalnız yoğun mimariler; MoE + sayfalama + karar başlığı yok. GGUF işinde I2_S tipi referans |
| CUDA int2 çekirdeği | Hayır | Hedefimiz CPU/düşük bellek; eğitim zaten sahte nicemlemeyle |
| Tüm model üçlü, squared ReLU, subln | Büyük mimari değişiklik | Öneri: 500M ablasyonunda subln ve dikkat/yoğun katmanların üçlüsü (VIZYON_FIKIRLERI'nde zaten var) |

Testler: `tests/test_bitnet.py` 8/8, eski testler 18/18.

### 16a. QAT karşılaştırması (proto_cpu 40M, Muon + WSD, 800 adım x 2.048 token, tek tohum)

`experiments/bitnet_qat_cpu.sh`, günlükler `runs/bitnet_qat/`. Aynı veri, aynı doğrulama pencereleri.

| Kol | Val 599 | Val 799 | Top-1 799 | 3 bite göre (799) |
|---|---|---|---|---|
| q3: 3 bit | 5,266 | **5,037** | 0,302 | — |
| q2: bugünkü 2 bit (üçlü absmax) | 5,296 | 5,056 | 0,300 | +0,019 |
| q158: BitNet üçlü (absmean) | 5,269 | 5,046 | 0,302 | **+0,009** |
| q158a8: BitNet üçlü + int8 aktivasyon | 5,270 | 5,047 | 0,301 | +0,010 |

Okuma: aynı 2 bitlik pakette absmean ölçek, 3 bitle arasındaki farkı yaklaşık yarıya indiriyor (599'da +0,030 → +0,003; 799'da +0,019 → +0,009). int8 aktivasyon bedava (+0,001). Çekinceler: model küçük ve erken (kayıp 5,0), tek tohum; q2 kolu adım 300'de bellekten düştü ve 200'deki kontrol noktasından farklı veri sırasıyla devam etti. Bu yüzden kanıt değil, güçlü bir yön.

**Öneri (karar Patron'un, K1 toplantısı 8 Ara):** 3 bite geçmeden önce Kaggle'da K1'in aynısını `--expert-bits 1.58` (gerekirse `--expert-act-bits 8` ile) tek kol koşmak (~7,8 saat, 2xT4). Fark 3 bitle +0,03 içinde kalırsa uzmanlar 2 bitte kalır: 12B ~3,6 GiB (3 bitte ~4,4 GiB).

### 16b. int8 x 2 bit C çekirdeği (12B uzman boyutu, 4 çekirdek, 32 uzman dolaşarak, 5 tur medyan)

`experiments/i2_cekirdek_olcum.py`, sonuç `runs/bitnet_qat/i2_cekirdek.json`.

| Yol | Bellek/uzman | 1 token, ms/uzman | 8 token, ms/uzman | 12B token başı uzman süresi (80 uzman) |
|---|---|---|---|---|
| float32 açık (bugünkü store="float32") | 32,3 MB | 0,82 | 2,18 | 66 ms |
| int8 kod (bugünkü store="int8") | 8,1 MB | 1,03 | 2,25 | 82 ms |
| **i2 C çekirdeği (paketli 2 bit)** | **2,0 MB** | **0,47** | 2,61 | **37 ms** |

Token token üretimde 1,76 kat hızlı ve 16 kat az bellek. 8 tokenlık ön doldurmada henüz yavaş (aktivasyon başına paket yeniden açılıyor); sıradaki iş BitNet'in 128'lik blok düzeni + AVX2/VNNI ile elle SIMD ve çok tokenda tek açma. Rastgele ağırlıkta göreli fark %2 aktivasyon nicemlemesinden; A8 ile eğitilmiş modelde çıktı eğitimle aynı (test).

## 17. Dış inceleme: AirLLM ve LoRA (CPU, 2026-11-19)

Kaynak: github.com/lyogavin/airllm (Apache-2.0, commit 56e297a, 19 Kas 2026) ve Patron'un paylaştığı LoRA anlatımı ("ceketi değil kolları değiştir"). **Yalnız fikir incelemesi; kod kopyalanmadı.** Plan başlamadan önce bağımsız uzmana (üçüncü göz, Opus 5.5; Fable 5.2 o an erişilemedi) danışıldı, düzeltmeleri aşağıya katıldı.

**AirLLM ne yapıyor:** hazır HF modellerini katman başına dosyalara bölüp her forward'da katmanı diskten okuyor, hesaplıyor, atıyor (önbellek yok). MoE'de uzman başına hook ile yalnız seçilen uzmanı okuyor. Ek olarak: sonraki katmanı iş parçacığıyla önden okuma, bitsandbytes 4/8 bit, büyük gömme tablosunu mmap, 2026/09'dan beri "akıtmalı LoRA eğitimi" (donuk taban diskten akar, gizli durumlar CPU'da, backward'da katman yeniden yüklenip yeniden hesaplanır) ve logits'i hiç tam oluşturmayan parçalı CE. Rakamları (125B'yi <6 GB'da eğitmek vb.) doğrulanmadı.

**Bizimle karşılaştırma:**

| AirLLM parçası | Bizde | Karar |
|---|---|---|
| Katman/uzman akıtma | `paged.py` önde: 2-3 bit paket, LRU, yerellik, önbelleğe göre yönlendirme (E1), önden yönlendirme (E2) | Yeni bir şey yok. Önbelleksiz akıtma kod çözmede çok yavaş. |
| 4/8 bit sıkıştırma | QAT 3 bit / üçlü 1.58 (bölüm 15, 16) | Biz öndeyiz. |
| mmap gömme | Gömme bağlı (tied): lm_head her tokenda tüm sözlüğü çarpar | Kazanç yok. Not: 12B gömmesi 246M param, bf16'da ~490 MB; gömme nicemleme ayrı konu. (15 Ara: Qwen sözlüğüyle tablo başına 389M; ayrı lm_head ile iki tablo bf16'da ~1,56 GB.) |
| İş parçacıklı önden okuma | Yok; i2 çekirdeği paketten doğrudan çarpıyor, açma adımı yok | İş parçacığı gereksiz; Faz 4'te tahmin edilen uzmanların memmap aralığına `madvise(WILLNEED)` yeter. |
| Parçalı CE | `model.py` tam logits (12B, T 4096, mikro-batch 8: ~12,6 GB yalnız logits) | Fikir doğru ama şimdi değil: AirLLM'ninki ağırlık gradyanı vermiyor (lm_head donuk varsayımı, tied gömmemize uymaz); çıkış KL'si, logit_z, MTP de tam logits istiyor. 12B GPU eğitiminde hazır kaynaşık çekirdek (Liger FLCE / CCE) kullanılır. T4'te bugünkü kazanç ~0,8 GB. |
| Akıtmalı LoRA eğitimi | Gerek yok: 12B 3 bitte ~4,4 GiB, RAM'e sığar | Desen (katman başına yeniden hesap) not edildi; bizde eksik parça **paketli uzmandan geri yayılım** (Wᵀ·g çekirdeği). 12B ince ayar CPU'da gerçekçi değil, T4 gerekir. |

**LoRA bizde nerede (sınır korunur: ön eğitim sıfırdan ve tam):**
(15 Ara düzeltmesi: 12B artık sıfırdan değil, Qwen tohumundan devralınır; sınırın güncel hali "devam eğitimi tam parametreli, LoRA yalnız sonra". Bölüm 24.)
- Ön eğitimde LoRA yok.
- 12B ön eğitim sonrası: JIFRAF işleri (karar, rapor, Türkçe yazım, kod) için **birleştirilmemiş** alan/görev adaptörleri; taban donuk, dosya ayrı (E4). Hedef: dikkat + ortak uzman (+ istenirse router). Routed uzmanlara yok (nicemli ve sayfalı kalsın). JEV karar başlığı hangi adaptörün yükleneceğini seçebilir; beceri dosyası (yol haritası) yöntemi metinle, adaptör ağırlıkla taşır.
- Boyut: 12B'de r=16 dikkat + ortak uzman ~11M parametre, bf16 ~22 MB (taban ~4 GiB yanında %0,5).
- Ek adaylar (üçüncü gözden): bağlam uzatma adaptörü (dikkat, LongLoRA tarzı); SFT sonrası self-spec kabulünü geri getiren adaptör.

### 17a. L1 ölçümü: alan uyarlaması, LoRA ve tam ince ayar (proto_cpu 40M)

Düzen: eğitilmiş proto_cpu, routed uzmanlar 3 bit PTQ (donuk taban), router denge bias'ı donuk. Alan: **code** (math şablonlu çıktı, taban kaybı 0,27, uyarlamaya yer yok). Belge düzeyinde ayrım: ilk %90 belge eğitim, son %10 alan val. Genel unutma: `val_bagimsiz/tr`. Her kol aynı eğitim pencereleri, 120 adım x 4 x 512 (~246K token), AdamW, ısınma + kosinüs; val 40 x 512 sabit pencere (eşli). LRU: katman başına %25 kapasite (8/32), pencere başına soğuk. Tek tohum. Kod: `jifraf12b/lora.py`, `tests/test_lora.py` (2/2: B=0'da çıktı birebir aynı; taban değişmez, adaptör kaydet/yükle), `experiments/lora_alan_olcum.py`, sonuç `runs/lora_l1/`.

| Kol | Eğitilen param | Dosya | Alan kaybı (Δ) | Genel kaybı (Δ) | Alan LRU isabet | Çıkış uyumu (alan) | Yönlendirme kayması JS (alan) |
|---|---|---|---|---|---|---|---|
| taban | 0 | – | 2,686 | 4,967 | 0,575 | 0,591 | 0 |
| tam ince ayar lr 1e-4 | 40,4M | (tüm model) | 2,614 (**-0,073**) | 5,016 (**+0,049**) | 0,587 | 0,612 | 0,0019 |
| tam ince ayar lr 3e-4 | 40,4M | (tüm model) | 2,640 (-0,047) | 5,238 (**+0,271**) | 0,584 | 0,608 | 0,0034 |
| LoRA dikkat | 164K | 0,35 MB | 2,671 (-0,015) | 4,971 (+0,004) | 0,579 | 0,603 | 0,0006 |
| LoRA dikkat+ortak lr 1e-3 | 247K | 0,53 MB | 2,670 (-0,016) | 4,969 (+0,002) | 0,580 | 0,603 | 0,0005 |
| LoRA dikkat+ortak lr 3e-3 | 247K | 0,53 MB | 2,670 (-0,017) | 4,979 (+0,012) | 0,579 | 0,607 | 0,0005 |
| LoRA dikkat+ortak + router | 321K | 0,68 MB | 2,668 (**-0,018**) | 4,974 (+0,007) | 0,585 | 0,605 | 0,0038 |
| yalnız router | 74K | 0,15 MB | 2,682 (-0,005) | 4,967 (0,000) | 0,581 | 0,593 | 0,0045 |

Okuma:
1. **Tam ince ayar alanı daha çok öğreniyor ama genel bilgiyi bozuyor.** En iyi tam ayar alan kaybını 0,073 düşürdü, genel kaybı 0,049 artırdı; lr 3e-4'te unutma +0,27.
2. **LoRA bu kısa koşuda tam ayarın kazancının ~%25'ini aldı, unutma neredeyse sıfır** (+0,002-0,007), parametrelerin %0,6'sıyla, 0,5 MB dosyayla. Literatürle uyumlu ("az öğrenir, az unutur"); 120 adım LoRA için kısa, uzun koşuda fark kapanabilir (ölçülmedi).
3. **Bize özgü riskler görünmedi:** yönlendirme kayması çok küçük (JS ≤ 0,005 bit), sayfalama önbellek isabeti düşmedi (hatta 0,575 → 0,58), self-spec taslak uyumu (çıkış uyumu) bozulmadı, alanda hafif arttı. Yani birleştirilmemiş adaptör sayfalama ve erken çıkış düzenimizi bozmuyor.
4. Router'ı eğitmek alanda küçük ek kazanç ve yönlendirme kayması getiriyor, isabeti artırıyor (0,585); tek başına zayıf.
5. **Çekinceler:** 40M model, tek tohum, kısa koşu, alan (code) ön eğitim karışımında da vardı. LoRA kolları arasındaki farklar (0,001-0,003) gürültü düzeyinde; LoRA ile taban, tam ayar ile LoRA farkları anlamlı görünüyor ama ikinci tohumla doğrulanmadı.

**Öneri (karar Patron'un):**
1. Plan değişmez; AirLLM'den kod alınmaz. Faz 4 notları: `madvise(WILLNEED)` ile önden okuma, paketli uzmandan geri yayılım çekirdeği (12B üstünde ince ayar için).
2. LoRA kuralı yol haritasına yazılsın: ön eğitim sonrası JIFRAF alan/görev adaptörleri birleştirilmemiş, dikkat + ortak uzman (+ router), routed uzmanlara yok, 12B'de ~22 MB/adaptör.
3. Asıl LoRA ölçümü 500M kapısında (K2) yapılsın: daha uzun koşu, 2 tohum, ölçüt "alan kazancı tam ayarın en az %50'si ve genel kayıp ≤ +0,01". Şimdi Kaggle kotası harcanmasın.
4. Parçalı CE 12B GPU eğitim kurulumuna (hazır çekirdekle) bırakılsın.

## 18. Yenilik taraması: web/GitHub/HF 2026 ve CPU ölçümü (20-21 Kasım 2026)

Patron isteği: "yeniliklere bak, uygunsa uygula". Aday tablosu, 3. göz danışması ve planın değişimi: `raporlar/yenilik_tarama_plan.md`. Daha önce incelenenler (Edge0, BitNet, AirLLM/LoRA, Astra, Muon, MTP, WSD, yerellik) tekrarlanmadı.

**Uygulanan (hepsi varsayılan KAPALI, K1 ve çalışan koşulara dokunulmadı; testler 58/58, yeni `tests/test_yenilik.py` 11 test, devam birebir):**
`--hyperball R` (MuonH, arXiv 2606.16899), `--cautious-wd`, `--muon-mom-warmup N` (0,85→0,95), `--zero-init-out`, `--expert-group G` (QAT ölçeği grup başına), `--qat-start-frac f` + `--qat-ramp-frac` (geç QAT, rampa w+α(q−w), geçişte 50 adım spike-skip muaf). Koşucu `experiments/yenilik_cpu.sh`, günlükler `runs/yenilik/`.

**Ölçüm (proto_cpu, 800 adım, B8×T256, Muon+WSD, kol başına 1 iş parçacığı; eğitim val, adım 799, aynı pencereler):**

A tarifi (taban runs/aa s0-s2: 4,573 / 4,583 / 4,594, ort. 4,583, yayılım 0,021):

| Kol | Tohum 0 | Tohum 1 | Δ (aynı tohumlu tabana) | Okuma |
|---|---|---|---|---|
| **Düz lr 1,2e-3 (kontrol)** | **4,523** | **4,529** | **−0,050 / −0,054** | Tek açık kazanç: lr 6e-4 bu rejimde düşük |
| Hyperball, lr 1,2e-3 | 4,556 | 4,569 | −0,017 / −0,014 | Düz lr 1,2e-3'ten 0,03-0,04 KÖTÜ: kazanç Hyperball'dan değil lr'den |
| Hyperball, lr 6e-4 | 4,633 | – | +0,060 | Zararlı |
| Momentum ısınması 200 adım | 4,562 | – | −0,011 | Nötr (ölçüt −0,03) |
| Sıfır başlatmalı çıkışlar | 4,577 | – | +0,004 | Nötr |

Bağımsız set (belge bootstrap, eşleştirilmiş; kayıp/token): lr 1,2e-3 tohum 0 EN −0,042 / TR −0,050; tohum 1 EN −0,037 / TR −0,059. Hyperball 1,2e-3 EN −0,025 / TR −0,025; momentum ısınması EN −0,015 / TR −0,018.

B tarifi (taban runs/bitnet_qat, aynı tohum/veri: 3 bit 5,037, üçlü absmean tam QAT 5,046):

| Kol | Val 799 | Δ tam QAT'ye | Δ 3 bite |
|---|---|---|---|
| Üçlü, geç QAT 0,6 (480. adımda açılır, 40 adım rampa) | 5,040 | −0,006 | +0,003 |
| Üçlü, grup 128 ölçek | 5,048 | +0,002 | +0,011 |

**Okuma:**
1. Hyperball (MuonH) bize kazanç getirmedi; 800 adımda ağırlık çürümesi zaten neredeyse etkisiz olduğundan beklenen buydu (3. göz uyarısı). Asıl bulgu yan üründü: **öğrenme hızı 6e-4 düşük**; 1,2e-3 iki tohumda ve bağımsız sette tutarlı −0,04..−0,06. Bu CPU rejimi (küçük batch, kısa koşu) yüksek lr'yi kayırır; Kaggle 80M (16k adım, B12×T512) ve 500M'e aynen taşınamaz, ama K1/Kaggle koşularının hepsi 6e-4 ile yapıldı ve lr hiç taranmadı.
2. Geç QAT, üçlü ile 3 bit arasındaki farkı 0,009'dan 0,003'e indirdi (tek tohum, fark gürültü mertebesinde). Yön doğru ve maliyetsiz: eğitimin %60'ı tam duyarlıkta. Asıl ölçüm Kaggle'da.
3. Grup 128 ölçek, momentum ısınması, sıfır başlatma: bu ölçekte fark yok; kod kapalı kalır.

**Öneri (karar Patron'un; K1 tarifine 8 Ara öncesi dokunulmaz):**
1. Sıradaki Kaggle koşusuna (K1b'den sonra) iki küçük kol: **lr 1,2e-3** (80M, K1 tarifi, 3 bit) ve **üçlü geç QAT 0,6**. 500M planına lr taraması (3 değer) eklensin.
2. Hyperball, grup ölçeği, momentum ısınması, sıfır başlatma: 500M'de lr taramasından sonra bir kez daha (ölçek etkisi olabilir); şimdi benimsenmez. Temkinli WD yalnız uzun Kaggle koşusunda anlamlı.
3. Uygulanmayan ama not edilenler: değer gömmeleri (500M'de 1-2 katmanda; bellek bedeli var), kapılı dikkat (500M), Router Prior Bias (SFT/LoRA'da router kaymasını önler), yeniden yazılmış Türkçe veri (≤600M ve ≤1x Chinchilla'da tekrardan iyi, 7B+'da değil: arXiv 2607.25271), WSD sönümünde kontrol noktası ortalaması. Uymayanlar: KL-SOAP (bellek ağır), TUON (Muon'a üstünlüğü 4B'de 0,004), XSA (−0,0008 nat), bigram hash gömme (milyonlarca satır, bellek hedefine ters), phi-Balancing (kayıpsız bias dengesi zaten var), CAT-Q (PTQ; QAT'miz var).

### 16c. K1b: BitNet üçlü uzman, K1'in birebir aynısı (Kaggle 2xT4, 2026-11-21)

Kaggle newaff/notebook191b028166 sürüm 1 (defter `kaggle/jifraf12b_k1b_bitnet_kaggle.ipynb`, `configs/k1b.json`; Kaggle'daki sürüm E2b defterinin üstüne BitNet yama hücresiyle kuruldu). proto80m, 16.000 adım, batch 12 x 512, lr 6e-4, Muon + WSD, yerellik kapalı, K1 ile aynı veri ve tohum. Toplam 526 dk (veri ~73 dk + eğitim 520/523 dk), hatalı kol yok.

| Kol | Val kaybı | Top-1 | Çıkış uyumu | 3 bite göre |
|---|---|---|---|---|
| K1 uzman 3 bit | **3,523** | 0,408 | 0,722 | — |
| K1 uzman 2 bit (üçlü absmax) | 3,591 | 0,400 | 0,728 | +0,068 |
| K1b üçlü absmean (BitNet) | 3,570 | 0,398 | 0,726 | **+0,047** |
| K1b üçlü absmean + int8 aktivasyon | 3,568 | 0,397 | 0,727 | +0,045 |

Val eğrisi (adım: absmax / absmean / 3 bit): 2000: 4,548 / 4,504 / 4,493 · 4000: 4,160 / 4,138 / 4,115 · 6000: 4,030 / 4,001 / 3,981 · 8000: 3,955 / 3,934 / 3,906 · 10.000: 3,932 / 3,909 / 3,869 · 12.000: 3,888 / 3,853 / 3,827 · 14.000: 3,763 / 3,745 / 3,697 · 16.000: 3,591 / 3,570 / 3,523.

Okuma:
1. **absmean gerçek bir iyileşme ama ölçütü geçmiyor:** aynı 2 bitlik pakette absmax'a göre -0,021 (farkın ~%30'u kapandı), 3 bite göre hâlâ +0,047; ölçüt ≤ 3,553 (3 bit + 0,03) tutmadı. Eğitim başında üçlü 3 bite çok yakın (2000'de +0,011), fark ilerledikçe ve WSD sönümünde açılıyor.
2. **CPU sinyali (16a, +0,009) iyimserdi:** 40M modelde 800 adımlık erken dönem, burada da görülen "başta yakın" bölgesine denk geliyordu.
3. **int8 aktivasyon bedava** (-0,002, gürültü içinde): C çekirdeğinin (16b) A8 girdisi kaliteye mal olmuyor.
4. Yönlendirme yerelliği değişmedi (pencere %90 uzman ort. ~%35-36).

Sonuç (K1 kararı, 8 Ara, Patron'un): öneri **uzman 3 bit** kalıyor. 2 bit seçilecekse absmax yerine absmean (`--expert-bits 1.58`) kullanılmalı; maliyeti +0,047. 3 bitte de BitNet'ten kalan kazanç int8 aktivasyon + paketli çekirdek fikri; 3 bitlik paket için çekirdek (I2_S benzeri, 4 bit kodla) ayrı iş.

### 16d. K1c: lr 1,2e-3 (3 bit) ve üçlü geç QAT 0,6 (Kaggle 2xT4, 2026-11-21)

Kaggle newaff/notebook2a8fdcf92d sürüm 3 (defter `kaggle/jifraf12b_k1c_kaggle.ipynb`, `configs/k1c.json`). K1 çıktısı girdi bağlıyken sürüm 2 72 dk "Queued" kaldı; girdi kaldırılınca anında başladı → **veri ve tokenizer yeniden üretildi** (parmak izi: tokenizer md5 f0e1736035eb0029df0e27faf27a27c1; K1/K1b'nin parmak izi kayıtlı değil). Toplam 426 dk (veri ~70 dk + eğitim 421/424 dk), hatalı kol yok, atlanan yok (log'da atlama satırı görülmedi).

| Kol | Val kaybı | Top-1 | Çıkış uyumu |
|---|---|---|---|
| k1c_lr12_3bit (lr 1,2e-3, 3 bit tam QAT) | 3,651 | 0,389 | 0,719 |
| k1c_158_gec06 (lr 6e-4, 1.58 absmean, QAT %60'tan) | **3,646** | 0,389 | 0,719 |

Val eğrisi (adım: lr12 3 bit / 1.58 geç): 2000: 4,518 / 4,557 · 4000: 4,245 / 4,192 · 6000: 4,159 / 4,085 · 8000: 4,092 / 4,006 · 10.000: 4,037 / 3,955 · 12.000: 4,018 / 3,946 · 14.000: 3,882 / 3,826 · 16.000: 3,651 / 3,646.

Okuma:
1. **Oturumlar arası val kıyaslanamaz:** iki kol da K1/K1b'den ~0,08-0,13 yüksek; K1b ile aynı lr'deki 1.58 kolu bile 3,570 yerine 3,646. Veri/val kümesi değiştiği için bu kayma beklenen; doğru kıyas bağımsız sette bpb (K1, K1b, K1c ckpt'leri gerekiyor).
2. **Oturum içi (aynı veri):** lr 1,2e-3 kolu 2000'de önde, 4000'den sonra 6e-4 kolunun (QAT kapalıyken) gerisinde ve sonda 3 bit olmasına rağmen üçlüden kötü değil ama iyi de değil (+0,005). K1/K1b'de aynı lr'de 3 bit üçlüden 0,047 iyiydi; bu, **lr 1,2e-3'ün 80M/16k adım rejiminde kazandırmadığına, büyük olasılıkla ~0,03-0,05 kaybettirdiğine** işaret ediyor (karışık: geç QAT etkisi de içinde). CPU'daki −0,05 kısa koşu/küçük batch rejimine özgü görünüyor.
3. **Geç QAT umut verici ama ayrıştırılamadı:** 1.58 geç kol, 3 bit lr12 kolunu yakaladı; tam QAT'li 1.58'e göre kazancı ancak bağımsız sette K1b ckpt ile ölçülebilir.
4. Yerellik: pencere %90 uzman ort. lr12 ~%37, geç QAT ~%35 (K1 ~%35-36).

Sonuç (geçici): 500M lr taramasının merkezi 6e-4'te kalır (1,2e-3 kaydırma ölçütü tutmadı). Kesin karar bağımsız set bpb ölçümünden sonra.

## 18b. Muon / AdamW öğrenme hızı ayrımı (CPU, 2×2, 22 Kasım 2026)

Soru: 18'de bulunan "lr 1,2e-3, 6e-4'ten iyi" kazancı Muon matrislerinden mi, AdamW gruplarından mı (gömme, lm_head, router, norm)? Yeni bayrak `--adamw-lr-mult` (AdamW grupları lr × m, aynı takvim). proto_cpu, 800 adım, A tarifi, kol başına 1 iş parçacığı. Plan ve 3. göz: `raporlar/paralel_colab_cpu_plan.md`. Koşucu `experiments/lr_ayrim_cpu.sh`, ölçüm `runs/val_bagimsiz/lr_ayrim.{npz,txt}`.

| Muon lr / AdamW lr | Eğitim val (t0 / t1) | Bağımsız set, aynı tohumlu tabana eşli bpb farkı ort(tr,en) (t0 / t1) |
|---|---|---|
| 6e-4 / 6e-4 (taban, aa) | 4,573 / 4,583 | 0 / 0 |
| 1,2e-3 / 1,2e-3 (lr12, bölüm 18) | 4,523 / 4,529 | (token kaybında −0,04..−0,06) |
| 1,2e-3 / 6e-4 | 4,609 / 4,610 | **+0,009 / +0,010** |
| **6e-4 / 1,2e-3** | **4,509 / 4,509** | **−0,023 / −0,021** |
| 6e-4 / 2,4e-3 | 4,480 / 4,491 | −0,026 / −0,028 |
| 6e-4 / 4,8e-3 | 4,492 / – | −0,024 / – |
| 2,4e-3 / 2,4e-3 | 4,530 / – | −0,011 / – |

(%95 aralıklar ±0,001: değerlendirme gürültüsü; tohum gürültüsü bağımsız sette 0,01-0,02, ama eşli farklar iki tohumda aynı yönde ve büyüklükte.)

Okuma: kazancın tamamı AdamW gruplarından geliyor; Muon'u 2 katına çıkarmak iki tohumda da zararlı (+0,01). Düz 2,4e-3 bu yüzden ×2 AdamW'den kötü. ×4 AdamW ×2'den yalnız ~0,003 iyi (tek tohum, kanıt değil). CPU rejimi (küçük batch, kısa koşu) yüksek lr'yi kayırır; 80M/500M'e aynen taşınmaz.
Sonuç: Colab K1d kolu düz 2,4e-3 yerine **Muon 6e-4 / AdamW 1,2e-3** (`k1d_a2_3bit`); K1c (düz 1,2e-3) ile farkı doğrudan "Muon ×2 etkisi"ni verir. 500M lr taraması Muon ve AdamW gruplarını ayrı taramalı. Ek (22 Kas): ×4 ikinci tohumda −0,028, ×8 −0,024: AdamW grupları için ×2-×8 arası düz bir tepe (×4 en iyi ama ×2'den farkı ~0,005, tohum gürültüsü içinde); fp16 sıçraması/atlanan adım yok. 80M'de güvenli seçim ×2, sonra ×4.

## 19. Dış inceleme: Inkling 2 Mini (Thinking Machines, döngülü MoE) ve bize uyan fikirler (22 Kasım 2026)

İstek: Patron, unsloth/Inkling-2-Mini-GGUF ve temel modeli thinkingmachines/Inkling-2-Mini'yi "MacGyver stratejisi" ve "kelebek etkisi" açısından incelememizi istedi. Kod değişmedi, karar verilmedi. Ayrıntılı plan, kaynaklar ve 3. göz görüşü: `raporlar/inkling2mini_plan.md`.
Terimler projede yazılı değil; okumamız: MacGyver = ücretsiz T4/CPU ve 4-8 GB cihazla zekice ucuz çözüm (ölçüt: bellek/hesap başına kazanç); kelebek etkisi = küçük mimari kararın ölçekte ve QAT/sayfalama/selfspec/erken çıkış/büyüme ile zincirleme etkisi.
Kaynak notu: HF bu kapsayıcıdan kapalı; GGUF deposunun dosya listesi ve config.json doğrudan okunmadı (değerler HF blog, model kartı, Miles tarifi, Goodfire yazısından). GGUF'un kendisi bize uymaz (llama.cpp "inkling2" mimarisi bizim MoE + karar başlığı + sayfalamamızı taşımaz).

**Model özeti:** 26,4B toplam / 3,4B aktif (döngüyle 5,4B etkin), 24 katman = 4 blok × 6; orta 12 katman aynı ağırlıkla 3 kez koşar (48 uygulama). Döngüler arası mesaj başta kapalı kapıyla girer (model döngüsüz başlar). Orta döngü, son-12 döngüsünü 28 testin 27'sinde yendi; döngüsüz eşdeğer aynı kayıp için çıkarımda %140 fazla hesap istedi. d 2304, GQA 24/8, her blokta 5 kayan pencere (1024) + 1 tam dikkat, dikkat batağı, çıkış kapısı, öğrenilen göreli konum, Attention Residuals. MoE 128 uzman top-8, sigmoid, ortak uzman yok, yumuşak tavanlı SwiGLU; 384 uzmandan kullanıma göre budanıp 1T token damıtmayla iyileştirildi. Uzmanlar baştan sona NVFP4 eğitildi, son 4 katman MXFP8, eğitildiği hassasiyette yayınlandı (~20 GB). DSpark taslak (3 katman, birkaç katmanın durumunu okur). Vocab 201K, bağlam 1M, Apache 2.0, Türkçe anılmıyor.

| # | Özellik | Bizde | Ne kazandırır (12B) | Risk / kelebek etkisi | Doğrulama (küçük deney) |
|---|---|---|---|---|---|
| I1 | Orta blok döngüsü | Yok | 16 saklı katman, orta 8 ×2 = 24 uygulama: 12,13B → 7,53B saklı, uzman 3 bit ~4,1 → ~2,4 GB, hesap aynı | Depo = bilgi kapasitesi, düşebilir; KV küçülmez (her ziyaret kendi KV'si); nicemleme hatası iki kez; tek bias geçiş dengesizliğini gizler | proto_cpu kolları: (a) 8 katman, (b) 6 saklı orta 2 ×2, (c) 8 saklı orta 4 ×2, (d) 6 katman döngüsüz, **(e) 8 katman döngüsüz, depo (b) ile eşit (daha az uzman)**. (b) ve (e) 3 tohum, 2000 adım, eşli bağımsız bpb + küçük çok adımlı sınav. Benimseme: (b), (e)'yi tohum yayılımının %95 aralığından fazla yenerse |
| I2 | Kapalı başlayan döngü kapısı | Uzman büyütme var | "Döngü sayısı" sıfır depolu yeni büyüme ekseni | Kapı 2. geçişin tüm artık değişimine konmalı: h1 + g·(f(h1) − h1), g=0 | Eğitilmiş ckpt'ye döngü ekle: anlık kayıp farkı < 1e-5, sonra eşit FLOP'ta kıyas |
| I3 | Değişken döngü (1-5), "effort" | Erken çıkış + conformal | Cihaza göre hız/kalite ayarı | Eğitim karmaşıklığı | I1 tutarsa: rastgele 1-3 geçişle eğitim, her geçiş sayısında val |
| I4 | 5 kayan pencere + 1 tam dikkat | Hepsi tam | KV 32K: 1,5 GiB → ~0,29 GB (4K'da etkisi küçük, 192 MB) | Uzun bağlam isabeti; tam dikkat katmanları döngü dışında kalmalı; yerel RoPE theta ~10K | proto_cpu T=2048 pencere 256: pencere ötesi konum kaybı (≤0,01 fark) + uzak passkey/kopya (≤5 puan) |
| I5 | Dikkat batağı + çıkış kapısı + yumuşak tavanlı SwiGLU | Yok | Kararlılık, aykırı değer azalır (düşük bit için) | Pencere kullanılırsa batak zorunlu | I4 ile birlikte tek kol |
| I6 | Karışık hassasiyet (son katmanlar yüksek bit) | Tüm uzmanlar 3 bit | Hassas katmanlara 4-8 bit, kalanlara üçlü | 40M'de hassasiyet sırası güvenilmez | K1 80M ckpt'de eğitimsiz katman katman nicemleme taraması |
| I7 | Fazla uzmanla başla, buda, damıt | Ters yönde (büyüme) | Eğitimde kapasite, dağıtımda küçük | Öğretmen yok, büyüme planıyla ters | ERTELE |
| I8 | 128 ince uzman, ortak uzman yok | 64 top-4 + ortak | Uzmanlaşma | Diskten çok küçük okuma (sayfalamaya kötü) | ERTELE (500M) |
| I9 | Çok katmanlı taslak (DSpark) | Katman 8 çıkış taslağı | selfspec kabulü 0,64-0,72'den yukarı | Ek küçük bellek | Donmuş proto_cpu'da 1 katmanlı taslak, eşit taslak maliyetinde kabul oranı |
| I10 | Attention Residuals | Klasik artık | Döngüde blok iletişimi | Karmaşık | ERTELE |
| I11 | Dev aktivasyon izleme (Goodfire d2027: tek koordinat normun %46'sı) | Yok | Nicemleme aykırı değer riski erken görülür | Yok | Mevcut ckpt'lerde katman başına max/rms ölçümü, eğitim yok |
| I12 | Baştan düşük bit eğitim | K1 tam QAT zaten bu | Yeni bilgi yok | – | Yok |

**Döngünün diğer parçalarla zincirleme etkileri (3. göz katkısı):** erken çıkış 1. geçiş sonuna konursa taslak = 1. geçiş, doğrulama = 2. geçiş (selfspec doğal çıkar) ama çıkış kaybı paylaşılan ağırlığı erken bitirmeye çeker (exit_weight düşür ya da çıkışı döngü önüne al); QAT döngü açıkken yapılmalı, kazanılan depo döngü katmanlarını 4 bite çıkarabilir; sayfalamada token başına okunan uzman sayısı aynı (24×4), kazanç havuzun küçülmesi (aynı RAM'de ~1,6x önbellek oranı); döngü katmanına büyütmeyle eklenen uzman iki geçişte de çalışır; yük bias'ı ve istatistiği ziyaret başına tutulmalı.

**Önerilen sıra (karar Patron'da):** I11 (eğitimsiz) → I1 kolları a-e (olur/olmaz kapısı: (b) (e)'yi yenmezse I2/I3 düşer) → I4+I5 → I2 → I9 → I6 taraması → I3. Tahmini maliyet: I1 CPU'da 3 eşzamanlı kolla ~1,5-2 gün; I11 ve I6 birkaç saat.

## 20. D1 sürerken paralel işler: TPU yolu, döngülü orta blok (I1), dev aktivasyon (I11) (25 Kasım 2026 gecesi)

Plan ve üçüncü göz (Opus 5.5; Fable kredisi bitik): `raporlar/paralel_tpu_dongu_plan.md`. Varsayılan davranış değişmedi (döngüsüz ve `loop`/`grouped` yolları eskisiyle aynı; ilk adım kaybı eski koşularla birebir).

**TPU yolu (Kaggle TPU v5e-8, kotası GPU'dan ayrı).** Kod: `moe_impl="static"` (moe_grouped.static_experts: sabit kapasite C = moe_capacity x ortalama atama, öncelik kapı skoruna göre, slot→token gather, düşme öncesi sayım yük bias'ına gider, günlükte düşen oran), `model.sync_free` (kayıp senkronsuz, taslak kaybı tüm konumlarda), `Muon.sync_free` (sonsuzluk denetimi maskeyle), router bias güncellemesi her yolda senkronsuz (sayısal olarak aynı). Ayrı yalın eğitim döngüsü `scripts/train_xla.py` (train.py'ye dokunmaz; bf16, ölçekleyici yok, `--data-bytes auto` = Python standart kütüphanesi bayt verisi, veri hazırlığı gerekmez). Testler `tests/test_tpu_yolu.py` (static düşmesiz = loop: çıktı, gradyan, yük sayımı; sync_free kayıp ve Muon aynı).
CPU'da XLA (torch_xla 2.9, PJRT_DEVICE=CPU): 50 adımda toplam 2 derleme (adım 0 ve optimizer durumu), lr her adım değiştiği halde sonra yeni derleme 0; XLA ile düz CPU kaybı tiny'de en çok 0,003 farklı.
Defter `kaggle/jifraf12b_tpu_duman.ipynb` (85 KB, girdisiz, ~30-45 dk; `scripts/make_kaggle_tpu_nb.py`): (1) fp32 30 adım XLA/CPU kayıp uyumu, (2) proto80m K1 tarifi (uzman 3 bit) tek çip 300 adım tok/s + yeni derleme, (3) batch 48. Ölçüt (3. göz): çalışıyor, yeni derleme 0, kayıp uyumlu ve ≥1x T4 (~9.500 tok/s, gruplu) = kullan; ≥1,5x = ana kaynak adayı; sonra 8 çip SPMD (12B'de FSDP tarzı parçalama gerekecek, DDP değil). Henüz yapılmayan: geç QAT/yerellik rampası TPU'da (Python float sabitleri yeniden derletir), MTP, değerlendirme/örnek üretimi.

**Döngülü orta blok (I1).** Config `loop_lo, loop_hi, loop_n` (varsayılan döngü yok); `cfg.schedule` (katman, ziyaret) sırası; her ziyaretin kendi KV'si, yük bias'ı `(ziyaret, E)`, yerellik/istatistik ziyaret başına; init ölçeği ve aux normalizasyonu uygulama sayısına göre; `exit_layer <= loop_lo`; `count_params` `compute_active`, `applications`. grow.expand_experts döngülü bias'ı da büyütür. Testler `tests/test_dongu.py` (5). train.py `--cfg ad=değer,...`.
Deney `experiments/dongu_cpu.sh` (A tarifi, proto_cpu, 800 adım): a = 8 katman (40,4M depo), b = 6 saklı [3,5) x2 (8 uygulama, depo 32,1M, hesap a ile aynı), e = 8 katman d_expert 58 (depo b ile eşit 32,0M, E ve k sabit, hesap biraz az), d = 6 katman döngüsüz (32,1M). Ölçüm bağımsız sette bpb (`runs/dongu/olcum_*.txt`), 3 bit = eğitim sonrası uzman PTQ (`experiments/ptq_kaydet.py`).

| Kol | eğitim val t0 / t1 | Bağımsız TR bpb t0 / t1 | TR 3 bit t0 / t1 | EN bpb t0 / t1 |
|---|---|---|---|---|
| a 8 katman (taban) | 4,579 / – | 2,0603 / – | 2,0605 / – | 2,5297 / – |
| b döngülü (6 saklı, orta 2 x2) | 4,607 / 4,598 | 2,0601 / 2,0454 | 2,0604 / 2,0458 | 2,5348 / 2,5359 |
| e eşit depo, döngüsüz | 4,585 / 4,584 | **2,0588 / 2,0390** | 2,0592 / 2,0393 | 2,5319 / 2,5367 |
| d 6 katman döngüsüz | 4,588 / – | 2,0612 / – | 2,0617 / – | 2,5365 / – |

**Sonuç (40M, 800 adım, 2 tohum; yön göstergesi, kanıt değil):** b − e bağımsız TR'de +0,0013 / +0,0064, 3 bitte +0,0012 / +0,0065, eğitim val'de +0,022 / +0,014. Önceden yazılan ölçüt (b − e ≤ −0,02 iki tohumda) **tutmadı**; işaret iki tohumda da döngünün aleyhine ama TR farkı tohum yayılımının (~0,015-0,02) içinde → **nötr / hafif olumsuz**. Aynı depoda döngü ekstra hesap harcıyor (b'nin aktif hesabı e'den ~%5 fazla) ama kazandırmıyor; b, d'yi (aynı depo, döngüsüz, az hesap) ancak 0,001 geçiyor. Eğitim sonrası 3 bit nicemleme bedeli her kolda ~0,0003-0,0004: döngüde nicemleme hatasının iki kez uygulanması bu ölçekte fark yaratmıyor. Karar önerisi: I1 bu ölçekte benimsenmez, I2/I3 ertelenir; 12B bellek hedefinde döngü yerine "aynı depoda daha geniş uzman" tercih edilir. Döngü yalnız 500M ablasyonunda tek bir kol olarak (Muon'un paylaşılan ağırlıktaki etkisi ölçeğe göre değişebilir) yeniden ölçülebilir; Inkling'in iddiası 26B ölçeğinde.

**I11 dev aktivasyon (eğitimsiz, `experiments/i11_aktivasyon.py`, bağımsız TR 16x256 token, `runs/i11_aktivasyon.json`).** 800 adımlık Muon koşuları (aa s1, s2, e2b kontrol): artık akışta tek kanal token normunun en çok %18-22'si, ortalama %6-7; tek "baskın kanal" tokenların %50-60'ında en büyük, max/rms 8-10. 12.000 adımlık proto_cpu (AdamW): tek kanal payı en çok **%54-70**, ortalama %11-13, max/rms 20-27, derinlikle büyüyor. Uzman ağırlık satırlarında max/rms ~3,2 ortalama / ≤5,6 (Gauss'a yakın; ağırlık nicemlemesi için sorun yok). Okuma: aykırı değer ağırlıkta değil aktivasyonda ve eğitim uzadıkça büyüyor (optimizer farkı karışık: proto_cpu AdamW). Etkisi A8 aktivasyon nicemleme (BitNet A8) ve KV nicemlemede; K1 80M ckpt (16.000 adım, Muon) Kaggle'dan inince aynı ölçüm yapılmalı; büyürse I5 (çıkış kapısı / dikkat batağı) ya da token başına değil kanal başına ölçek düşünülmeli.

## 21. Dış inceleme: uzu (trymirai, MIT, 2 Aralık 2026)

Ne: Rust ile yazılmış cihaz üstü **çıkarım** motoru (eğitim yok). Ana hedef Apple Metal (Mac/iPhone, birleşik bellek); yeni motorda CPU, Vulkan, WebGPU arka uçları da var. Python/Swift/TS/Kotlin bağları. Modeller kendi dönüştürücüleriyle ("trymirai/...-M") hazırlanıyor.
Desteklenenler: MoE (yönlendirilen + paylaşılan uzman, top-k), DeltaNet / kısa evrişim / seyrek dikkat karışımları, ağırlık nicemleme yalnız uint4, int8, uint8, uint2 (3 bit ve üçlü/BitNet YOK). Spekülatif çözme: DFlash (hedef modelin ara katman gizli durumlarına bakan blok taslakçı, mask token ile bir blokta birden çok token) ve Weaver + güven başlığı (ağaç taslak, derinlik sınırlı).
Eğitime katkı: yok. Tarif değişmez.
Sonraya adaylar (çıkarım dondurması 500M sonrası kalkınca):
- U1 dağıtım hedefi: 2B/12B ürünü Mac/iPhone'a koymak için hazır motor. MoE yapımız (paylaşılan+yönlendirilen) birebir oturuyor. Engel: 3 bit desteklemiyor, ya 4 bit (u4) ya 2 bit (u2) dışa aktarım gerekir; K1'de 2 bit 3,591 vs 3 bit 3,523, yani u2 bedelli. Karar o gün.
- U2 DFlash tarzı taslak: selfspec.py / E3 (self-spec ile blok önyükleme) için alternatif. Taslakçı hedefin ara katmanlarını kullanıyor, ayrı küçük model gerektirmiyor. Eğitim sonrası küçük ek eğitimle eklenir, omurgayı değiştirmez.
- U3 "izlenebilir hesap": her çekirdek çıktısını referans uygulamayla katman katman karşılaştırma. Kendi dışa aktarımımızda (GGUF/uzu) doğruluk testi olarak bedava alınacak alışkanlık.

## 22. Dış inceleme: SubQ Savant (Subquadratic, kapalı API, 2 Aralık 2026)
Ne: 4M bağlamlı ticari model, "içeriğe göre seyrek dikkat" (SSA: her token hangi konumlara bakacağını içerikten seçer, doğrusal ölçekleniyor). Ağırlık, kod, makale yok; ölçümler şirketin kendi ölçümü. Fikir yeni değil (NSA/DeepSeek seyrek dikkat, MoBA ailesi), yenilik iddiası ölçek ve fiyat.
Eğitime katkı: yok. Tarif değişmez. TPU'da içeriğe bağlı dağınık okuma (gather) verimsiz, faz 1'e uygun değil.
Sonraya adaylar (uzun bağlam / son eğitim aşamasında):
- S1 sentetik çok adımlı uzun bağlam verisi: programla üretilen, cevabı doğrulanabilir "dağınık bilgiyi topla" görevleri. Bedava, CPU'da üretilir; bağlam uzatma aşamasında kullanılır.
- S2 hedef uzunlukta eğit: uzatmaya (extrapolation) güvenme, uzun bağlam isteniyorsa kısa bir uzun-dizi eğitim aşaması ekle.
- S3 çekimser kalma ayarı: modelin kendi cevabını çok kez örnekleyip tutarsızsa "bilmiyorum" dedirtmek; RL'de yanlış cevaba çekimserlikten fazla ceza. Uydurmayı azaltır, ek model gerekmez.

## 23. Dış inceleme: "Her LLM mühendisinin okuması gereken 12 makale" listesi (amitiitbhu, X, 4 Aralık 2026)
Liste klasik makalelerden oluşuyor, yeni yöntem yok. Tarif değişmez, yeni deney yok.
- Şimdi (bedava, bilgi/denetim): FlashAttention → TPU'da karşılığı MaxText splash attention; 2B defterinde `attention` ayarı yok, varsayılan `autoselected` TPU'da genelde splash seçer. Sonraki koşu açılışında günlükten bir satırla doğrulanır, ayar değişmez.
- 12B planına girdi: Kaplan ölçekleme yasaları + Chinchilla (~20 token/aktif parametre). Elimizdeki 40M/500M/2B kayıplarından eğri uydurmak yeni koşu gerektirmez; 12B token bütçesi ve boyut kararında kullanılır. Not: 5-10B token, 2B için Chinchilla'nın (~40B) altında; bu bilinçli bütçe kısıtı.
- Sonra (hizalama fazı): DPO (ödül modeli/RL yok, ucuz) > InstructGPT RLHF/PPO (pahalı). CoT: SFT verisinde adım adım çözümler (D2 matematik damıtmasıyla uyumlu). GPT-3: az örnekli (few-shot) değerlendirme biçimi.
- Sonra (ürün/çıkarım): RAG, eğitimsiz; küçük modelin bilgi açığını kapatır.
- Zaten var: Transformer, LLaMA tarzı mimari (Qwen tohumu), LoRA (L1).
- Uymaz: BERT (çift yönlü kodlayıcı, bizim model yalnız çözücü).

## 24. Faz 1 sonu: not edilen adayların işlenmesi (5 Aralık 2026, üçüncü göz Opus 5.5 danışıldı)
Patron: "not ettiklerin dahil kaldığımız yerden devam". Yeni koşu yok, hepsi masa başı.
- **Splash attention (doğrulandı):** MaxText 4b5b24c `attention_op.py`: `autoselected` + TPU + eğitim + uzunluk ≥128 → `tpu_flash_attention` (splash çekirdeği). 2B defterinde ayar değişmez.
- **Eğitim eğrisi uydurması (faz 1, kararlı faz 400-9200 adım, 0,1-2,4B token):** L(D)=1,994+0,490·D^-0,180 (D milyar token, rmse 0,0006). Kararlı uzantı: 3B'de 2,396, 6B'de 2,349, 10B'de 2,318. WSD sönümü ~-0,05 ekliyor (11200'de 2,352; son ~2,345 beklenir). **Uyarı:** bu bir ölçekleme yasası değil, 36T tokenla eğitilmiş tohumun uyum eğrisi. Tek boyut olduğu için N/D dengesi çıkarılamaz. Yalnız "0,6B'de token iki katına çıkınca ~-0,05 nat" bilgisini verir. 12B boyut/bütçe yalnız Chinchilla'dan alınır.
- **12B gerçek hesap:** Chinchilla 12B × 240B token ≈ 1,7e22 FLOP. Bu, v5e'de %35 MFU ile ~70K çip-saat (onbinlerce $). 300 $ kredi ≈ 250 çip-saat ≈ 12B için ~0,9B token. (15 Ara düzeltmesi: MoE'de hesap aktif parametreyle yapılır: 6 × 1,96B × 240B ≈ 2,8e21 FLOP, %35 MFU'da ~11 bin çip-saat (~13 bin $), gerçekçi %14 MFU'da ~28 bin çip-saat. 300 $ ≈ 250 çip-saat ise 12B için ~2-5B token eder. Ayrıntı YOL_HARITASI bölüm 5.) **Sonuç: 12B sıfırdan eğitilemez.** 12B yolu = açık ağırlıklı tohumdan devralma/upcycling + damıtma + LoRA (sarı yol, 26 Kas onayı) ve küçük token bütçesi (1-5B). Ön eğitim gücü 2B'de harcanır.
- **12B planına adaylar (deney yok, sırası gelince):**
  - µP/CompleteP lr aktarımı: 2B'de bulunan lr'yi 12B'ye taşımak için. Muon ile µP aktarımı yayımlanmış sonuçla kanıtlanmış değil, ancak küçük ızgarayla doğrulanırsa kullanılır.
  - Katmanlar arası KV paylaşımı / değer artığı: KV önbelleğini ve belleği düşürür (kelebek etkisi: 12B çıkarımında 3 bit ile birleşince en büyük bellek kazancı). Devralınan tohumda yapılırsa uyum eğitimi gerekir.
  - İnce taneli MoE (Amazon Ergo, 256 uzmandan 8 aktif): faz 2 bitince hatırlatılacak (2 Ara notu).
- **Faz 2'ye geçiş kapısı (son kayıt ölçülmeden önce sabitlendi):** Aşağıdakilerden biri olursa geçiş durur, teşhis yapılır:
  - Belebele-tr eşli farkın %95 aralığının tamamı -0,05'in altında kalması.
  - Biçim testinin 0,95'in altına düşmesi.
  - XCOPA-tr'nin Qwen'in anlamlı biçimde gerisine düşmesi.
  4400'deki -0,029 (aralık üst ucu -0,001) tek başına engel değildir.
- **Üçüncü gözün bedava önerileri:**
  - Kaynak/dil başına bits/byte raporlamak, çünkü nats/token farklı sözlüklerle karşılaştırılamaz.
  - Son 2 kaydı ağırlık ortalamasıyla birleştirmek (10800 ile 11200'ün yerine 11200 ile 11444, model çorbası).
  - Değerlendirmeyi 3 bit nicemlenmiş modelle de yapmak.
  - Faz 2'de uzmanlar özdeş başlamasın (Drop-Upcycling gürültüsü), yük dengeleme kaybı ve router kararlılığı izlensin.
  - v5e-8 (8×16 GB) belleğinde 2,4B MoE ile Muon durumu sınırda kalabilir, koşudan önce bellek hesabı yapılmalı.
- **Faz 2 bellek ön hesabı:** 2,4B parametre için fp32 ana ağırlık, gradyan ve Muon momentumu toplam ~29 GB tutar (Adam kolundaki küçük tensörler ihmal edilebilir). FSDP ile 8 çipe bölününce bu, çip başına ~3,6 GB eder. Kalan ~12 GB aktivasyona gider. pdb 16 ve seq 2048 ile remat=full'da sığması beklenir, sığmazsa bekçi pdb 8 ve 4'e iner. Koşudan önce CPU provasında `max_utilization` günlüğüyle doğrulanacak.

## 25. Dış inceleme: Theta, ağırlık uzayı temel modeli (Weight Space Labs, X, 9 Aralık 2026)

Ne: ağırlıkları okuyup yazan cVAE (200M/1B/3B, HF: weightspacelabs/theta-*, kod github.com/weightspacelabs/theta, lisans doğrulanamadı). 50.000 HF modeli (<3B) ile eğitilmiş; nöron ağırlıkları 256'lık token. Model gömme (%94 aynı alan komşusu), latent'te "refine" (orijinalin altında: ResNet-50 76,3→67,4), latent'te Adam (CIFAR CNN 2,8x az adım, ama adım pahalı, duvar saati kazancı yok). LLM: yalnız 7,75M GPT-2 denendi, kayıp 4,75 → en iyi 5,75; büyük LLM test edilmedi.

Karar (üçüncü göz Opus 5.5 katıldı): 12B'ye ve JIFRAF uygulamasına katkı YOK, deney açılmaz.
- MoE uzman başlatma: kopyala+gürültü upcycling bedava ve daha iyi.
- Nicemleme: kayıplı sıkıştırma, 3 bit QAT'a yaklaşmıyor.
- Birleştirme: TIES/DARE/SLERP zaten var.
- Ölçek: 12B eğitim dağılımı dışında; 2B bile milyonlarca ağırlık tokenı, TPU bütçesini yer.
- Checkpoint izleme: kayıp eğrisi, normlar, CKA aynı bilgiyi ucuza verir.
Yeniden bak: Theta ≥1B LLM'de başlatma/upcycling ile ölçülebilir kazanç yayımlarsa (lisans netleşmek şartıyla).

## 26. Dış inceleme: LingSante (hibrit KDA + Gated MLA + çok öğretmenli damıtma) ve WeightSpace uzman haritası (10 Aralık 2026, üçüncü göz Opus 5.5)

2B ikiz tarifine DOKUNULMAZ (donmuş, faz 2 koşuyor). Aşağıdakiler 12B/sonraki ölçek adayıdır, öncelik sırasıyla:
1. **Çok öğretmenli on-policy damıtma** (en güçlü, 12B yolunun omurgası, D hattı + bölüm 24). Öğrenci örnekler, öğretmen log-olasılık verir (GKD tarzı). Kısıt: logit KL için öğretmen tokenizer'ı ortak olmalı (Qwen3 ailesi); başka aile ancak metin düzeyinde (yeniden yazım/örnek). Bedava: Kaggle T4/Colab'da öğretmen logit'i önceden çıkarılıp kaydedilir (emek çöpe gitmez).
2. **KV önbellek küçültme, ucuzdan pahalıya.** Kaba hesap (planın 12B'si: 24 katman, 4 KV kafası, 128 boyut, fp16): token başına 2 × 24 × 4 × 128 × 2 bayt = **48 KiB** → 4K bağlamda **192 MiB**, 8K'da 384 MiB, 32K'da **1,5 GiB** (int8 KV ile yarısı: 4K 96 MiB, 32K 0,75 GiB). Bölüm 1 ve I4 satırıyla aynı. (15 Ara düzeltmesi: ilk yazımda 48 katman ve 8 KV kafası alınmış, sonuç 4 kat büyük çıkmıştı: ~196 KB/token, 4K'da ~0,8 GB, 32K'da ~6,4 GB.) 8 GB'ta 3 bit ağırlık (~4,6 GiB, Qwen sözlüğüyle) yanında KV 4-8K'da küçük, 32K'da hissedilir. Tohum 48 katmanlı bir Qwen MoE'den (ör. Qwen3-30B-A3B, 4 KV kafası) devralınırsa token başına 96 KiB: 4K'da 384 MiB, 32K'da 3 GiB fp16. Bu yüzden (a) bedava ve yeterli; (c) yalnız ≥32K hedefinde gündeme gelir. Sıra: (a) KV nicemleme 8/4 bit (eğitimsiz, bedava), (b) katmanlar arası KV paylaşımı (bölüm 24), (c) Gated MLA'ya dönüşüm (TransMLA/MHA2MLA, uyum eğitimi ister). Kelebek etkisi: MLA latent'i + 3 bit QAT etkileşimi ölçülmedi; latent nicemleme kapıya eklenir.
3. **Hibrit KDA lineer dikkat (3:1 / 7:1) EN SONDA.** Devralınan tam dikkatli tohumu çevirmek dikkat aktarımı damıtması ister (LoLCATs/Mamba-in-Llama tarzı); MaxText'te KDA çekirdeği yok (TPU'da Pallas yazmak gerekir), CPU çıkarım çekirdek desteği belirsiz. Kapı: uzun bağlam (≥32K) ihtiyacı ölçümle kanıtlanırsa. Genel kural: dikkati sonradan dönüştürmek yerine istenen dikkat türünü zaten taşıyan açık tohum seç.

**Uzman benzerlik haritası (WeightSpace fikri) UYGULANDI:** scripts/uzman_harita.py (CPU, TPU gerekmez). Katman başına 64×64: düz kosinüs cos_W, başlangıçtan fark kosinüsü cos_dW (asıl ikiz teşhisi, rastgele taban ~0, eşik 0,5), wo çıktı alt uzayı SVD benzerliği (k/d tabanına göre normalize), uzman başına yürüyüş ||ΔW||/||W0|| (medyanın %10'u altı = ölü aday). t=0 (dense2moe, Drop 0,2): dilim içi cos_W ~0,68 (kopya0-j ~0,80, i-j ~0,64), dilimler arası ~0. Sentetik testte ikiz ve ölü uzmanı doğru buldu; cos_W ikizi GÖSTERMEDİ (0,67), yalnız cos_dW gösterdi. Haritayı router yük dağılımı olmadan kesin yorumlama; ikiz adayını fonksiyonel çıktı kosinüsüyle (>0,95) teyit et. Router bias kopya 0'ı öne çektiği için asıl risk ikizleşme değil ölü kopyalar.
Doğrulandı: MaxText (4b5b24c) Muon, MoE wi_0/wi_1/wo için mdn((-2,),(-1,)) kullanır → her uzman/katman ayrı ortogonalleşir, uzmanlar birbirine bağlanmaz.
Ne zaman: her faz 2 kaydında değerlendirme defterinde, başlangıç = dense2moe çıktısı (adım 0). Eğitim durdurulmaz; sonuç 12B'de uzman sayısı/ince taneli MoE (Ergo hatırlatması) kararına girdi olur.

## 27. Nicemleme kararı: faz 1 son kaydı (11443) üzerinde gerçek ölçüm (10 Aralık 2026)
Kaynak: Kaggle jifraf2b-deger sürüm 10 (scriptVersionId 380533855), nicem2b.py, tr_web_hq_val 250 belge (735.636 bayt), eşli bootstrap %95. 12 saat sınırında W2A8 vb. son konfigler koşmadan kesildi; karar için gerekenler tamam.
fp bpb 0,7777. Δbpb [aralık95]: W16A8 +0,0031 [0,0028; 0,0034] · W16A8_H +0,0004 [0,0003; 0,0005] · W4A8_H +0,033 · W3A16 +0,200 · W3A16_H +0,160 · W3A8 +0,207 · W3A8_H +0,160 [0,149; 0,177] · W3A8_Hg (H 1024) +0,196 · W2A16_H +1,770.
Aktivasyon aykırıları: blocks.2.ffn.w2 girişi max 1802 (medyanın ~995 katı, kanal 55, "massive activation"), blocks.27.ffn.w1/w3 max 369 (~43×), blocks.2 attn ~35×.
KARAR: (1) 2 bit ELENDİ: W2-H farkı W3'ün ~11 katı, %1 ölçütünün çok dışında. (2) Hadamard (blok 128) KABUL: A8'de aralık tamamen iyileşme (0,0031→0,0004), W3'te de 0,207→0,160; geniş 1024 blok daha kötü. (3) Sonuç tarifi 3 bit ağırlık + A8 + Hadamard-128. (4) Ancak eğitimsiz (RTN) 3 bit +0,16 bpb (~%21) pahalı: 3 bit yalnız QAT/geç QAT ile (K1 tarifindeki gibi) ya da GPTQ ile kullanılabilir; 4 bit PTQ (+0,033, %4) acil yedek. GPTQ kıyası faz 2 kaydında tekrar ölçümle birlikte eklenecek. Faz 2 (MoE) kaydında aynı ölçüm tekrarlanır.
