# JIFRAF-2B faz 2: yoğun → ince taneli MoE upcycling (6 Ara 2026, üçüncü göz Opus 5.5 danışıldı)

Faz 1 kapısı geçildi (son model 11443: Belebele 0,384 = Qwen, XCOPA 0,616 > 0,558 anlamlı, biçim 0,981).

## Tasarım (kesin)
- MaxText qwen3_moe: 28 katman, d 1024, 64 uzman × 384, top-8, norm_topk_prob=true, ortak uzman yok. Toplam ≈2,4B, aktif ≈0,57B (token başı işlem yoğunla aynı). 8×3072 top-2 seçeneği reddedildi (aktif 0,84B, 1,5× maliyet).
- Başlatma:
  - Uzman e = dilim (e mod 8) kopyası, kopya no e//8. Dilim düzeni slice-major tutarlı.
  - w2 ×8 (top-8 kapı ağırlığı ~1/8).
  - Router N(0, 0,01²), fp32.
  - Eşdeğerlik testinden SONRA Drop-Upcycling r=0,2: her uzmanda ara nöronların %20'si, ilgili matrisin ortalama ve std'siyle yeniden çekilir (kopyalar ayrışır).
- CPU eşdeğerlik testi (Drop öncesi):
  - (a) Zorlanmış yönlendirme: her dilimin 0. kopyası seçilir, kapı 1/8. Ölçüt: max|Δlogit| < 1e-3, Δkayıp < 1e-4 (fp32).
  - (b) Serbest yönlendirme, adım 0: kayıp ≤ 2,85.

## Eğitim
- Muon lr 1e-4, WSD: ısınma %1, son %20 sönüm, son lr 1e-5. Router Adam kolunda.
- Muon uzmanları [E, L, in, out] tensöründe uzman başına ortogonalize etmeli. muon_utils.py 4b5b24c okunarak doğrulanacak (en sinsi hata: düzleştirme).
- load_balance_loss_weight 1e-2, z-loss 1e-3, megablox, capacity_factor -1 (token düşürme yok). Bellek taşarsa pdb 16'dan 8'e iner.
- Veri: ilk ~3B token faz 1 verisinin yeni karıştırma tohumuyla 2. epoğu. Taze veri Kaggle CPU'da paralel hazırlanır. Sönüm (%20) yalnız taze veriyle yapılır. Karışım TR .55, Edu .25, Math .10, kod .10.
- Bütçe: MFU %18-22 beklenir (~80-90K tok/s), haftada ~5B token. Hedef 6B token (sönüm 1,2B). Eğri düşmeye devam ederse 10B.

## Bekçiler ve kapılar
- Kayıp, 200 adımlık EMA'yı 0,25 aşarsa son kayda dönülür, parti atlanır. İkinci kez olursa lr ×0,7.
- Ölü uzman: payı 0,1/64'ün altında kalan uzmandır. 1000. adımda oranları %10'u aşarsa aux 3e-2'ye çıkar. Uzman yükü tek tipin 4 katını aşarsa alarm verilir.
- Router: normalize entropi < 0,5 veya max logit > 30 → alarm.
- Kapılar:
  - 0,5B tokende eval kaybı < 2,352, değilse dur.
  - 2B tokende eval kaybı < 2,30, değilse yoğun modele dön.
  - Sonda Belebele ≥ 0,384 ve XCOPA ≥ 0,616.

## Hatırlatma
Faz 2 bitince 12B planı için Amazon Ergo tarzı ince taneli MoE (256 uzmandan 8'i aktif) adayı Patron'a hatırlatılacak.

## 8 Ara düzeltmesi: router önceliği
İlk TPU denemesinde ilk kayıp 9,75 çıktı ve bekçi 9 dakikada durdurdu. Sebep: rastgele router 64 uzmandan 8'ini rastgele seçiyor. Aynı dilimin kopyaları birden çok seçilip bazı dilimler hiç seçilmeyince FFN'in ~%35'i her katmanda kayboluyor. CPU'da öğrenilmiş küçük modelde tekrarlandı: yoğun 1,228; rastgele router 2,611 (drop ile 2,911). Düzeltme: `routed_bias=true`, 0. kopyalara +2 router bias'ı (başta her dilimden 0. kopya seçilir), Drop yalnız 1-7. kopyalara uygulanır → 1,230. Router çekirdeği öğrendikçe ve yük dengeleme kaybı ile diğer kopyalar devreye girer.
