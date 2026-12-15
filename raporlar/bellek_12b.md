# 12B eğitimini Kaggle TPU v5e-8 belleğine sığdırma (15 Ara 2026)

Soru: 12B eğitim durumu (~146 GB) v5e-8'in toplam HBM'ine (8 x 16 GiB = 128 GiB = 137,4 GB) sığmıyor.
İki yol küçük modelde karşılaştırıldı: (a) ağırlık, gradyan ve momentum bf16 (Muon), (b) yönlendirilen uzmanlar donuk,
yalnız dikkat ve ortak uzman eğitiliyor. Ayrıca 12B için MaxText ayarlarıyla kalem kalem bellek hesabı.

Kod: `scripts/bellek_kucuk.py` (deney), `scripts/bellek_analiz.py` (özet + bootstrap), `scripts/bellek_12b_hesap.py`
(bellek hesabı). Sonuçlar: `raporlar/bellek_12b_kucuk.json`, `raporlar/bellek_12b_hesap.json`, `raporlar/bellek_12b_egri.png`.

## Özet

- **TPU AOT derlemesi (15 Ara gece, bölüm 4):** istenen ayarlarla (hepsi bf16 + rastgele yuvarlama, Muon, FSDP 8,
  remat full, sözlük döşeme 4) 12B v5e-8 için CPU'da gerçekten derlendi. Derleyici **sığmıyor** diyor: çip başı 16,43 GiB,
  kullanılabilir 15,75 GiB. Fazlanın kaynağı Muon: optax Muon'u uzman matrislerinin Gram çarpımlarını (1280 x 1104 x 1104)
  her çipte bölmeden kuruyor. **Sığdıran en küçük değişiklik:** `muon_type=maxtext_muon muon_use_all_to_all=true`
  (aynı Muon, uzmanları çiplere dağıtarak ortogonalleştiriyor): 14,94 GiB, 0,81 GiB pay; pdb 2 ve 4 de sığıyor.
  Küçük ikizde iki Muon 8 adımda aynı kaybı veriyor (en büyük fark 0,001, yazdırma yuvarlaması).
- 146 GB iddiası doğru, ama MaxText'in varsayılan fp32 ayarı için (12 bayt/parametre). Faz 2 koşucusu zaten
  `mu_dtype=bfloat16` kullandığından bugünkü ayar 122 GB; yine de çip başına geçici bellekle 16 GiB'i aşıyor.
- (a) bf16 + Muon: düz (en yakına) yuvarlamada güncellemelerin %94'ü kayboluyor ve kayıp referansın 0,028 bpb gerisinde
  kalıyor (tohumdan bu yana kazancın yaklaşık yarısı). Rastgele yuvarlamayla (`param_update_stochastic_rounding=true`)
  fark +0,0004 bpb, gürültü düzeyinde. Sıçrama, NaN, ölü uzman yok. Bellek: 73 GB durum; çip başına 14-22 GiB, sınırda.
- (b) donuk uzmanlar: kayıp referansın 0,017 bpb gerisinde (kazancın yaklaşık üçte biri gidiyor), router yükü bozuluyor
  (en yüklü uzman ortalamanın 1,27 katı, referansta 1,04). Kararlı. Bellek: MaxText'te olduğu gibi 98,5 GB (gradyanlar yine
  hepsi için hesaplanıyor), yamayla 30 GB (çip başına ~8 GiB, rahat).
- Öneri: (a) rastgele yuvarlamayla. Kayıp kaybı yok ve MaxText'te tek ayar; ancak sığdığını TPU derlemesi göstermeli.
  (b) daha çok bellek kazandırıyor ama kalite bedeli var, MaxText yaması ve gerçek bir MoE tohumu istiyor.

## 1. Küçük model deneyi

Kurgu (CPU, torch 2.15):
- Model: JifrafLM (bu repo), d 256, 6 katman (1 dense), 32 uzman top-4, d_uzman 96, ortak uzman 192, bayt sözlüğü (257).
  14,48M parametre, bunun 11,80M'i yönlendirilen uzman (12B'deki %89'a yakın oran: %81).
- Veri: UD Türkçe ağaç bankaları (kenet, penn, boun, tourism; CC BY-SA, repoya konmadı) + proje JSONL'leri; 7343 belge.
  Belgeler karıştırılıp %6 değerlendirme (256 x 257 baytlık pencere), kalan %60 evre 0, %40 evre 1.
- Evre 0 (ortak tohum): tam fp32 + Muon/Adam, 1200 adım, lr 2e-3 WSD. Değer bpb 8,07 -> 1,73.
  Amaç: (b) yolunun anlamlı olması için uzmanların önceden eğitilmiş olması (12B'de tohum bu rolü oynar).
- Evre 1 (karşılaştırma): tohumdan 600 adım, lr 1e-4 WSD (faz 2 koşucusunun tepe lr'si), B 16 x T 256, 2 tohum.
  - ref: fp32 ağırlık + fp32 gradyan + bf16 momentum (bugünkü faz 2 ayarı).
  - a_yakin: ağırlık, gradyan, Muon momentumu ve Adam nu bf16; güncelleme en yakına yuvarlanır (ana fp32 kopya yok).
  - a_sr: a_yakin + rastgele yuvarlama (MaxText `param_update_stochastic_rounding=true` karşılığı).
  - b: yalnız `.attn.` ve `.ffn.shared.` eğitilir (1,72M / 14,48M); uzmanlar, router, denge bias'ı, gömme, norm donuk.
- Optimizer optax/MaxText Muon'u taklit eder: beta 0,95 Nesterov, Newton-Schulz 5 adım, consistent_rms 0,2,
  weight decay 0,1; gömme/lm_head/norm için Adam (b2 0,95). Kırpma 1,0. Router yük bias'ı (kayıpsız denge) açık, b'de donuk.
- Ölçülenler: değer bpb eğrisi, sıçrama (EMA200 + 0,25 bpb üstü adım), NaN, gradyan normu, son %25 adımda ölü uzman ve
  en yüklü uzmanın ortalamaya oranı, bf16 yuvarlamada tamamen kaybolan güncelleme oranı, göreli adım (|Δw|/|w|).

Sonuçlar (600 adım sonu değer bpb, iki tohum; fark ref'e göre, 256 pencere üzerinde eşli bootstrap %95 GA):

| rejim | tohum 0 | tohum 1 | fark | %95 GA | sıçrama | NaN | yuvarlamada kaybolan | göreli adım | en yüklü/ort. uzman | eğitilen |
|---|---|---|---|---|---|---|---|---|---|---|
| ref | 1,6734 | 1,6726 | 0 | | 0 | 0 | - | 2,8e-4 | 1,04 | 14,48M |
| a_yakin | 1,7006 | 1,7008 | +0,0277 | [+0,025, +0,031] | 0 | 0 | %94 | 1,3e-4 | 1,04 | 14,48M |
| a_sr | 1,6737 | 1,6731 | +0,0004 | [+0,0001, +0,0007] | 0 | 0 | %87 (yansız) | 9,8e-4 | 1,07 | 14,48M |
| b | 1,6902 | 1,6900 | +0,0171 | [+0,015, +0,019] | 0 | 0 | - | 3,3e-4 | 1,27 | 1,72M |

Başlangıç (tohum) 1,7306 bpb; ref 600 adımda 0,058 bpb kazandı. Eğriler: `raporlar/bellek_12b_egri.png`.

Gözlemler:
- a_yakin: Muon adımı lr x 0,2 = 2e-5 civarında; ağırlık RMS'i ~0,05-0,06 olduğundan göreli adım ~4e-4, bf16'nın yarım
  ulp'u (~2e-3 göreli) altında kalıyor. Güncellemelerin %94'ü ağırlığı hiç değiştirmiyor. Sonuç kararlı ama yavaş öğrenme. WSD'nin sönme kısmında
  lr düştükçe kaybolan oran %97'ye çıkıyor.
- a_sr: tek tek güncellemelerin çoğu yine aynı değere yuvarlanıyor ama beklenen değer doğru; göreli adım gürültü yüzünden
  büyük görünüyor (9,8e-4), kayıp ref ile aynı. Fark istatistik olarak sıfırdan ayrılıyor ama 0,0004 bpb, gürültü eşiğinin
  (0,01) çok altında.
- b: dikkat ve ortak uzman tek başına öğrenmeyi taşıyor ama eksik; router ve denge bias'ı donuk olduğu için yük dengesi
  bozuluyor (dikkat değiştikçe router girdisi kayıyor). Router'ı da eğitmek (12B'de 3,3M parametre) bunu düzeltebilir,
  denenmedi. Gradyan normu daha düşük (0,34-0,35'e karşı 0,42-0,43). CPU'da adım %30 daha hızlı (uzman ağırlık gradyanı yok).
- Hiçbir rejimde sıçrama, NaN ya da ölü uzman yok; bu ölçekte kararlılık farkı görülmedi.

## 2. 12B bellek hesabı (kalem kalem)

Parametreler (`jifraf12b()`, meta aygıtta sayıldı): toplam 12,134B; yönlendirilen uzmanlar 10,853B, dikkat 0,378B,
dense FFN (4 katman) 0,315B, ortak uzman 0,339B, router 0,003B, gömme (96K, bağlı) 0,246B.
Faz 2 koşucusu gibi Qwen sözlüğü (151 936) ve ayrı lm_head kullanılırsa toplam 12,665B.

MaxText (HEAD a652251) varsayılanları: `weight_dtype=float32`, `grad_dtype=float32`, `mu_dtype` boş (ağırlığı izler),
Adam nu her zaman ağırlık dtype'ında (optax sınırı). Muon 2B matrislere, Adam gömme/norm'a uygulanır.

Durum belleği (96K bağlı sözlük; GB = 1e9 bayt; çip başı = toplam / 8):

| senaryo | MaxText ayarı | ağırlık | grad | mu | nu | toplam GB | çip GiB |
|---|---|---|---|---|---|---|---|
| S0 varsayılan | weight/grad/mu fp32 | 48,5 | 48,5 | 48,5 | 1,0 | 146,6 | 17,1 |
| S1 faz 2 bugün | mu_dtype=bfloat16 | 48,5 | 48,5 | 24,3 | 1,0 | 122,3 | 14,2 |
| S2 (a) | weight_dtype=bfloat16, grad_dtype=bfloat16, mu_dtype=bfloat16, param_update_stochastic_rounding=true | 24,3 | 24,3 | 24,3 | 0,5 | 73,3 | 8,5 |
| S3 (b) MaxText olduğu gibi | S1 + trainable_parameters_mask | 48,5 | 48,5 | 1,4 | 0 | 98,5 | 11,5 |
| S4 (b) yamalı | donuk uzman bf16, ağırlık gradyanı yok | 25,7 | 2,9 | 1,4 | 0 | 30,0 | 3,5 |
| S5 (a)+(b) | S2 + S4 | 24,3 | 1,4 | 1,4 | 0 | 27,1 | 3,2 |

"146 GB" iddiası S0 ile birebir tutuyor (12 bayt/parametre). Faz 2 koşucusu zaten `mu_dtype=bfloat16` verdiği için
bugünkü ayar 10 bayt/parametre, yani 122 GB; durum belleği toplam HBM'e sığıyor ama geçici bellekle sığmıyor (aşağıda).

Çip başına geçici bellek (pdb 1, S 2048, `remat_policy=full`, `scan_layers=true`, `ici_fsdp_parallelism=8`):
- Katman girişleri (remat full): 24 x 2048 x 2560 x 2 B = 0,23 GiB.
- Logit + softmax gradyanı, fp32: 2 x 2048 x V x 4 B = 1,47 GiB (96K) / 2,32 GiB (Qwen 151K). pdb 4'te 5,9 / 9,3 GiB;
  `num_vocab_tiling=4` bunu pdb 1 düzeyine indirir.
- FSDP toplama: bir MoE katmanının 64 uzmanı (542,6M parametre) her çipe toplanır, bir sonraki önden getirilir:
  bf16'da 2,0 GiB, fp32 toplanırsa 4,0 GiB. `ici_expert_parallelism=8` ile her çip yalnız 8 uzmanı tutar (bu kalem düşer,
  yerine token all-to-all gelir).
- MoE ara etkinlikleri (ileri+geri, bir katman): 0,26 GiB.
- Muon Newton-Schulz geçicileri: uzmanlar istiflenmiş tek yaprak (20 katman x 64 uzman). Alt sınır bir yaprak bf16
  (MaxText muon x.dtype'ta çalışır): 1,6 GiB; üst sınır üç yaprak aynı anda fp32: 9,4 GiB. Uzmanlar donuksa 0,1-0,4 GiB.
  Bu kalem en belirsiz olanı; gerçek değeri ancak derlenmiş programın bellek dökümü söyler.

Çip başına toplam (durum + geçici, pdb 1, tiling 1), 16 GiB'e karşı:

| senaryo | 96K bağlı | Qwen 151K bağsız |
|---|---|---|
| S1 faz 2 bugün | 19,8 - 27,6 | 21,5 - 29,4 |
| S2 (a) | 14,1 - 21,9 | 15,4 - 23,3 |
| S3 (b) MaxText olduğu gibi | 15,5 - 15,9 | 16,9 - 17,2 |
| S4 (b) yamalı | 7,5 - 7,9 | 8,5 - 8,9 |
| S5 (a)+(b) | 7,2 - 7,6 | 8,2 - 8,5 |

Okuma:
- S1 sığmaz. S2 (a) ancak Muon geçicileri alt sınıra yakınsa ve logit küçük tutulursa sığar; sınırda.
- S3: MaxText'in `trainable_parameters_mask`'ı pre_train döngüsünde yalnız optimizer durumunu kaldırır. Gradyanlar
  yine tüm parametreler için fp32 hesaplanır ve kırpma tüm ağaç üzerinden yapılır (train.py ~780-840,
  optimizers.py multi_transform). Bu yüzden (b) MaxText'te yamasız 98,5 GB'ta kalır, sınırda.
- S4 için MaxText'te değişiklik gerekir: donuk uzman ağırlıklarını `nnx.Param` dışında bir değişken türünde
  (ör. `nnx.Variable` alt sınıfı) ve bf16 tutmak; `value_and_grad` yalnız `nnx.Param` üzerinden alındığı için bu
  ağırlıklara gradyan ve optimizer durumu oluşmaz. Bu yama yazılmadı ve denenmedi (burada JAX/TPU yok).

## 3. Ölçülemeyenler
- ~~TPU'da derleme yok~~ (15 Ara gece: derlendi, bölüm 4). Bölüm 2'deki geçici bellek kalemleri tahmindir;
  derleyicinin rakamları bölüm 4'te.
- 12B'nin kendisi koşulmadı; küçük model 14,5M, bayt sözlüklü, CPU'da. bf16 yuvarlama kaybı lr x 0,2 / ağırlık RMS
  oranına bağlı; 12B'de ağırlık RMS'i farklı olacağı için oran doğrudan taşınmaz.
- MaxText `qwen3_moe` bloğu ile JIFRAF mimarisi aynı değil: JIFRAF sigmoid router + kayıpsız denge bias'ı + her zaman
  açık ortak uzman kullanıyor; faz 2 koşucusu softmax top-8 ve ortak uzmansız (`shared_experts=0`). 12B'de ortak uzman
  için `shared_experts` ayarı kullanılmalı (qwen3.py'de destek var).
- (b) yalnız uzmanlar zaten eğitilmişse anlamlı: dense'ten çoğaltılmış özdeş uzmanlar dondurulursa farklılaşamaz.
  Gerçek bir MoE tohumu (ör. reap-qwen3 dalındaki budanmış Qwen3-30B-A3B) gerekir.

## 4. TPU AOT derlemesi (15 Ara gece)

**Derleme gerçekten çalıştı.** Aşağıdaki rakamların hepsi XLA derleyicisinin kendi bellek analizinden
(`compiled.memory_analysis()` ve TPU'nun `memory-usage-report` dökümü) geliyor; tahmin değil. Tek istisna v6e satırı,
o da yalnız karşılaştırma için. Hepsi çip başına GiB.

### Nasıl derlendi
- MaxText `a652251` (15 Ara), `jax[tpu]` 0.12.1 + libtpu, Python 3.13, CPU'da `train_compile.py`,
  `compile_topology=v5e-8`, tek dilim. v5e için derleyicinin kullanılabilir dediği HBM: **15,75 GiB** (16 GiB değil).
- Faz 2 koşucusunun sabitlediği `4b5b24c` sürümünde `param_update_stochastic_rounding` ayarı yok; bu yüzden
  `a652251` kullanıldı. 12B koşusunda sabitleme en az bu sürüme çekilmeli.
- Mimari eşleme: MaxText'te GQA + ilk 4 katman yoğun + ortak uzman + sigmoid router (bias'lı) veren hazır bir blok yok.
  `decoder_block=deepseek` (yoğun/MoE ayrımı, ortak uzman, `routed_score_func=sigmoid`, `routed_bias=true`) alındı ve
  `attention_type=global` iken MLA yerine standart GQA + QK-norm kullanması için küçük bir yama yazıldı:
  `scripts/aot/maxtext_deepseek_gqa.patch` (+40 satır, yalnız `models/deepseek.py`). Ortak uzman 2208 =
  `shared_experts=2` x `moe_mlp_dim=1104` (tek SwiGLU, ara boyut 2208).
- Parametre sayısı 12.665.292.544 (bölüm 2'deki 12,665B ile aynı). Durum (ağırlık + Muon mu + gömme ve lm_head için
  Adam nu, hepsi bf16) soyut şekillerden 6,08 GiB/çip (`aot_12b/durum_taban.json`); derleyicinin argüman boyutu 6,31 GiB.
  Aradaki ~0,23 GiB büyük olasılıkla 1104'ün 128'in katı olmamasından gelen dolgulu yerleşim; doğrulanmadı.
- Betik: `scripts/aot/aot_12b.py` (ayarlar dosyanın başında). Her koşunun günlüğü ve sonucu `raporlar/aot_12b/`.

### Sonuçlar (v5e-8, tümü pdb 1, 2048 bağlam)
| Koşu | Fark (istenenin üstüne) | Sonuç | Argüman | Geçici | Toplam |
|---|---|---|---|---|---|
| taban | yok (istenen ayarlar) | **sığmıyor** | | | 16,43 |
| tile16 | `num_vocab_tiling=16` | sığmıyor | | | 16,43 |
| seq1024 | `max_target_length=1024` | sığmıyor | | | 16,43 |
| router_adam | `muon_include_routers=false` | sığmıyor | | | 16,43 |
| mxmuon | `muon_type=maxtext_muon` | sığmıyor | | | 18,56 |
| opt_host | `optimizer_memory_host_offload=true` | sığmıyor | | | 18,85 |
| **mxmuon_a2a** | `muon_type=maxtext_muon muon_use_all_to_all=true` | **sığıyor** | 6,31 | 8,63 | **14,94** |
| mxmuon_a2a_pdb2 | + `per_device_batch_size=2` | sığıyor | 6,31 | 8,63 | 14,94 |
| mxmuon_a2a_pdb4 | + `per_device_batch_size=4` | sığıyor | 6,31 | 8,47 | 14,78 |
| ep8 | `ici_fsdp_parallelism=1 ici_expert_parallelism=8` | sığıyor | 6,10 | 8,69 | 14,79 |
| taban_v6e | yok, ama `v6e-8` (32 GiB) | derlendi | 6,31 | 8,26 | 14,56 |

Sığmayanlarda toplam, derleyicinin hata iletisindeki rakam (`HLO temporaries (16.43G) exceeds available HBM (15.75G)`;
bu rakam argümanları da içeriyor). Sığanlarda toplam = argüman + geçici (çıktı argümanla aynı yeri kullanıyor);
üretilen kod ayrıca ~0,1 GiB.

### Taban neden sığmıyor
`aot_12b/v5e_taban_bellek_raporu.txt` en büyük kalemleri gösteriyor:
- **3,03 GiB:** 6 adet `bf16[1280,1104,1104]`, yani 64 uzman x 20 MoE katmanının Muon Newton-Schulz Gram matrisleri.
  optax Muon'u bunları FSDP'ye bölmeden her çipte tam kuruyor.
- Çok sayıda 900 MiB'lık `bf16[1280,1104,320]` ve `bf16[64,20,320,1104]` ara tamponu (yine Muon adımı).
- 742 MiB `bf16[2560,151936]` (lm_head toplanmış hali) ve `f32[320,151936]` logit parçaları.

Yani zirve, aktivasyonlarda değil **optimizer adımında**. Bu yüzden sözlük döşemesini artırmak, bağlamı kısaltmak ya da
router'ları Muon dışına almak hiçbir şeyi değiştirmiyor (hepsi 16,43). Optimizer'ı ana belleğe almak ise daha kötü (18,85).

### Sığdıran en küçük değişiklik
**`muon_type=maxtext_muon` + `muon_use_all_to_all=true`.** İstenen ayarların hiçbiri değişmiyor (bf16, rastgele yuvarlama,
Muon, FSDP 8, remat full, döşeme 4); yalnız Muon'un MaxText'teki bölünmüş uygulaması seçiliyor. Uzman matrisleri
ortogonalleştirmeden önce all-to-all ile çiplere dağıtılıyor: Gram matrisleri çip başına `[160,1104,1104]` (388 MiB).
Sonuç 14,94 GiB, **0,81 GiB pay**. pdb 2 ve 4 de sığıyor (zirve yine optimizer adımı).
Tek başına `maxtext_muon` (all-to-all olmadan) daha kötü: 18,56.

Aynı matematik mi: `scripts/aot/muon_esdeger.py` küçük ikizi (aynı blok, 8 sahte CPU cihazı, FSDP 8, fp32) iki Muon ile
8 adım eğitiyor. Kayıplar optax `[8.81, 7.045, 5.617, 4.455, 3.583, 3.024, 2.701, 2.532]`, maxtext+a2a
`[8.81, 7.045, 5.617, 4.455, 3.584, 3.023, 2.701, 2.533]`; en büyük fark 0,001 (`aot_12b/muon_esdeger.json`).
İkisi de aynı Newton-Schulz katsayılarını (3.4445, -4.7750, 2.0315; 5 adım), Nesterov'u ve aynı ölçeklemeyi kullanıyor.
Bu küçük koşu GQA yamasının ileri ve geri geçişte çalıştığını da gösteriyor.

Alternatif: `ep8` (FSDP yerine 8 yollu uzman paralelliği) de sığıyor (14,79), ama istenen `ici_fsdp_parallelism=8`
ayarını değiştirdiği için ikinci seçenek.

### Dikkat
- Rastgele yuvarlama, uzman tensörleri boyutunda `u32` rastgele bit tamponu açıyor (sığan ayarda en büyük kalem
  `u32[64,20,1104,320]`, 1,76 GiB). Pay daralırsa ilk bakılacak yer burası.
- v6e satırı yalnız karşılaştırma: derleyici v6e'de farklı zamanlıyor, v5e'nin sığıp sığmadığını göstermez.
- Gerçek TPU'da koşulmadı. Derleyicinin bellek analizi çalışma zamanı parçalanmasını ve XLA dışı tamponları kapsamıyor;
  0,81 GiB pay bunlar için.
- Mimari, JIFRAF'ın PyTorch tanımıyla şekil olarak eşleşiyor ama ağırlık aktarımı ve sayısal eşdeğerlik denenmedi.
