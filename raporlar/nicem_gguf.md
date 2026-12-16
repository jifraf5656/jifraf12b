# W3A8_H (GPTQ, 3 bit) JIFRAF modellerini llama.cpp GGUF'a aktarma

Tarih: 2026-12-15. Dal: `nicem-gguf-w3h128` (`nicem-moe-gptq` üstüne).

## Biçim

- Ağırlık `Q3_H128`: giriş ekseni blok-köşegen Hadamard-128 ile döndürülmüş, 128'lik grup başına asimetrik 3 bit.
  Blok 52 bayt = 3,25 bit/ağırlık: fp16 ölçek `d`, int16 sıfır noktası `z` (GPTQ'nun `z`'si 0..7 dışına çıkabildiği
  için), 32 bayt alt 2 bit + 16 bayt üst bit. Değer `(q - z) * d`.
- **Döndürme ağırlığa gömülü.** Dönüştürücü GPTQ/QAT'in sakladığı döndürülmüş ağırlıktan tam sayı kodları geri kurar
  (`q = round(w/s) + z`, `(q - z) * s == w` bit bit denetlenir) ve paketler; yeniden nicemleme yok.
- Etkinlik `Q8_H128`: çalışma sırasında satır başına Hadamard-128, sonra simetrik int8 (satır absmax / 127, yarıda
  çifte yuvarlama). PyTorch `a_nicem` ile aynı sayı işlemleri (gerçek fp32 bölme, aynı kelebek sırası).
- Gömme, lm_head, router, expert_bias, normlar ve logit bias tam duyarlık (`--fp-tip f16` ile fp16).
- llama.cpp yaması (`llama_cpp/`): iki yeni ggml türü, AVX2/VNNI nokta çarpımı, satırı bölmeden etkinlik dönüşümü
  (`mul_mat`, `mul_mat_id`), `jifraf` mimarisi (yoğun + MoE: baştaki yoğun katmanlar, sigmoid yönlendirme +
  expert_bias, ortak uzman). Yalnız CPU arka ucu.
- Neden mevcut türler değil: `Q3_K` simetrik ve 16'lık alt bloklu; GPTQ ızgarası (asimetrik, grup 128) birebir
  taşınamıyor. llama.cpp'deki hazır Hadamard yolu da döndürmeden sonra int8 etkinlik nicemlemesi yapmıyor.

## Doğruluk: llama.cpp = PyTorch

`scripts/gguf_dogrula.py`: küçük modeller JIFRAF Duet Türkçe metninde kısa eğitildi (bayt sözlüğü; d256, 4 katman,
GQA 4/2, hd64), W3A8_H ile nicemlendi, GGUF'a çevrildi, 16 değerlendirme penceresinde (256 token, eğitimde yok)
logitler karşılaştırıldı. Referans: ölçekleri fp16'ya yuvarlanmış PyTorch modeli (GGUF'taki sayılarla aynı). KV f32.

"Gürültü tabanı": PyTorch'u kendisiyle karşılaştırma; A8 girdisine fp32 makine duyarlığı düzeyinde (2^-23) gürültü
eklenince oluşan fark. int8 yuvarlama sınırındaki değerler toplama sırasına duyarlı olduğu için iki doğru
uygulama arasında bundan daha küçük bir fark beklenemez.

| model | bpb PyTorch | bpb llama.cpp | ort. abs. logit farkı | en olası token aynı | gürültü tabanı: ort. fark / aynı token |
|---|---|---|---|---|---|
| yoğun, RTN (dönüştürücüde `--rtn`) | 2,09778 | 2,09768 | 0,0069 | %99,76 | 0,0090 / %99,56 |
| yoğun, GPTQ | 2,07439 | 2,07434 | 0,0071 | %99,85 | 0,0090 / %99,68 |
| yoğun, GPTQ + QAT (40 adım) | 2,07710 | 2,07700 | 0,0073 | %99,78 | 0,0090 / %99,78 |
| MoE, GPTQ (1 yoğun + 3 MoE katmanı, 16 uzman top-4, ortak uzman) | 2,37439 | 2,37447 | 0,0042 | %99,76 | 0,0034 / %99,83 |

Logit std ≈ 3,3. Tam duyarlık bpb: yoğun 2,07607, MoE 2,37433.

- Fark her modelde gürültü tabanı düzeyinde; bpb farkı en çok 0,0001.
- Token token üretim yolu (her adımda tek token) da aynı: yoğun en olası token %100 aynı, MoE %99,8.
- MoE'de tek bir konumda logit farkı 1,5'e çıkıyor; gürültü tabanında da 0,95'lik böyle bir konum var. Uzman seçimi
  sınırda olan tokenlarda küçük bir fark seçilen uzmanı değiştiriyor. Ortalama ve bpb etkilenmiyor.
- KV önbelleği llama.cpp varsayılanı f16 olunca ort. fark 0,012'ye çıkıyor, bpb farkı yine ≤ 0,0003.
- **fp16 ölçek etkisi** (fp32 ölçekli asıl PyTorch modeline göre): |Δbpb| ≤ 0,00015.

## Hız ve bellek (8 GB sınırı)

**Bu ölçüm gerçek 8 GB'lık bir makinede yapılmadı.** 15 GB RAM'li, 4 çekirdekli bulut sanal makinesinde (Intel Xeon
2,3 GHz, AVX-512 VNNI, takas yok) llama-bench, belleği 8 GB ile sınırlanmış bir cgroup içinde çalıştırıldı.
İşletim sistemi ve diğer uygulamaların payı yok; gerçek 8 GB makinede kullanılabilir bellek daha az ve işlemci
farklı olacaktır. Hiçbir koşuda sınıra dayanılmadı (failcnt 0).

Eğitilmiş 2B ağırlıkları bu ortamda yok (Hugging Face ve GPU erişimi yok, faz 2 MoE için PyTorch yükleyicisi yok).
Bu yüzden hız için gerçek boyutlarda, rastgele kodlu sentetik GGUF'lar kullanıldı; hız ve bellek ağırlık
değerlerine bağlı değil. Sözlük 64k, gömme ve lm_head f32. 4 iş parçacığı, 3 tekrar, t/s.

| model | yükleme | tepe RSS (MB) | pp512 | tg128 | pp512 @2048 | tg128 @2048 |
|---|---|---|---|---|---|---|
| yoğun 0,57B (faz 1, Qwen3-0.6B gövdesi), Q3_H128, 671 MB | mmap | 1225 | 240 | 31 ± 12 | 158 | 19,7 |
| aynı | belleğe | 1225 | 243 | 41,0 | 149 | 19,5 |
| aynı, Q4_0 (karşılaştırma), 737 MB | belleğe | 1291 | 690 | 73,9 | 261 | 21,6 |
| MoE 2,42B (64 x 384, top-8), Q3_H128, 1395 MB | belleğe | 1967 | 224 | 39,1 | 145 | 19,4 |
| aynı, Q4_0, 1736 MB | belleğe | 2308 | 309 | 53,5 | 184 | 20,2 |
| twin2b 2,51B (3 yoğun + 64 x 512 top-4 + ortak 1024), Q3_H128, 1539 MB | belleğe | 1694 | 322 | 44,9 | 246 | 41,9 |

Tepe RSS, 2048 + 640 bağlamın f16 KV önbelleğini ve hesap tamponlarını içerir. Tüm tablo:
`raporlar/nicem_gguf_bellek_8g.json`.

- Bellek: üç model de 8 GB'ın çok altında (en çok ~2 GB). Q3_H128, Q4_0'dan %20 küçük (MoE).
- **Güncelleme:** yeniden paketlenmiş GEMV/GEMM çekirdekleriyle Q3_H128 artık bu makinede Q4_0 düzeyinde (yoğun
  pp512 696, tg128 77; MoE 610 / 69). Ayrıntı: `raporlar/nicem_gguf_hiz.md`. Aşağıdaki madde ilk sürüm içindir.
- Hız (ilk sürüm): yeni çekirdek Q4_0'dan yavaş. Üretimde (tg) MoE'de Q4_0'ın %73'ü, yoğunda %55'i; istem işlemede (pp)
  yoğunda %35'i. Q4_0'ın yeniden paketlenmiş GEMM çekirdekleri var; Q3_H128 her satır için ayrı nokta çarpımı
  kullanıyor ve etkinlik dönüşümünde Hadamard yapıyor. Uzun bağlamda fark kapanıyor (dikkat baskın).
- mmap kipinde yoğun modelin tg ölçümü ilk tekrarda sayfa yüklemesi yüzünden dalgalı (±12).

## Sınırlar

- Faz 2 MoE'nin gerçek checkpoint'i dönüştürülemedi (PyTorch yükleyicisi yok); MoE yolu küçük modelde doğrulandı.
  Faz 2 softmax yönlendirmesi (`--gating softmax`) ve logit bias (faz 1) llama.cpp'de var ama doğrulanmadı.
- Gerçek JIFRAF sözlüğü (`--spm`) bu ortamda denenmedi; doğrulama bayt sözlüğüyle (`tokenizer none`) yapıldı.
- Yalnız CPU; CUDA/Metal/Vulkan çekirdeği yok. ARM NEON yolu yok (skaler yola düşer, yavaş).
- Bir uzmanı nicemlenmemiş (nic=False) QBank tek GGUF tensörüne konamaz; dönüştürücü hata verir.

## Dosyalar

- `scripts/jif2gguf.py`: dönüştürücü (`--ckpt`, `--rtn`, `--sentetik`, `--spm`, `--fp-tip`, `--gating`).
- `scripts/gguf_dogrula.py`: PyTorch eşdeğerlik testi. Sonuçlar: `raporlar/nicem_gguf_dogrula.json`.
- `scripts/nicem_gptq.py`, `scripts/nicem_moe.py`: QAT sonrası ve banka RTN/GPTQ sonrası `s`/`z` ızgarası artık
  saklanıyor (dönüştürücü için). Nicemleme sonuçları değişmedi (eski kodla bit bit aynı, denetlendi).
- `llama_cpp/`: llama.cpp yaması (`08c00f2` üstüne temiz uygulanıyor), `jif_logits.cpp`, `olc_bellek.py`, README.
