# Budanmış Qwen3-30B-A3B (REAP, 48 uzman) için Q3_H128 GGUF

16 Aralık 2026. Dal: `nicem-gguf-qwen3moe` (temel: `nicem-gguf-w3h128-hiz`, hızlı çekirdekli yama).

## Özet

- `scripts/jif2gguf.py` artık Qwen3-MoE checkpoint'lerini (`--hf`) llama.cpp'nin kendi `qwen3moe` mimarisine yazıyor:
  softmax yönlendirme, top-8, seçilen ağırlıkların toplamla normalleştirilmesi (`norm_topk_prob`), q/k RMSNorm,
  NEOX RoPE. Yamaya mimari eklemek gerekmedi; Q3_H128 ağırlıklar bu grafikte doğrudan çalışıyor.
- Ağırlıklar: dikkat ve uzmanlar RTN W3A8_H (Q3_H128, 3,25 bit). Router ve normlar F32. Gömme q4_k, lm_head q6_k
  (varsayılan; `--gomme-tip` / `--cikis-tip` ile q4_0…q8_0, f16, bf16, f32).
- Budama iki yoldan: `reap_qwen3.py --kaydet 48` çıktısı doğrudan, ya da budanmamış checkpoint + `--reap
  reap_puanlari.json --uzman 48` (uzmanlar ve router satırları seçilir). İkisi bayt bayt aynı dosyayı verdi.
- Gerçek ağırlıklar bu ortamdan indirilemedi (Hugging Face ve Kaggle 403). Doğrulama, aynı mimaride küçültülmüş ve
  eğitilmiş bir modelde yapıldı; tam boy için bellek ve hız gerçek boyutta rastgele kodlu GGUF ile ölçüldü.
  Tam modelin dönüştürülmesi ve Türkçe bpb'si için Kaggle not defteri hazır (`kaggle/qwen3moe_gguf.ipynb`), koşulmadı.
- Tam boy dosya **5,23 GB** (4,88 GiB, 12,40 milyar parametre; token başına etkin ~3,0 milyar).
  Bu VM'de 8 GB sınır altında **tg128 16,9 t/s, pp512 98 t/s**; 5 GB sınırda da aynı hız. Model kendi başına ~5 GB ister. 8 GB'lık bir Windows
  dizüstünde sığar ama dar; ayrıntı aşağıda.

## Dosya biçimi

| tensör | tür | boyut (48 uzman) |
|---|---|---|
| `blk.*.ffn_{gate,up,down}_exps` (48 × 3 × 768 × 2048 × 48 katman) | Q3_H128 | 4,11 GiB |
| `blk.*.attn_{q,k,v,output}` | Q3_H128 | 0,34 GiB |
| `token_embd` (151936 × 2048) | q4_k | 0,16 GiB |
| `output` (lm_head) | q6_k | 0,24 GiB |
| `ffn_gate_inp` (router), normlar | F32 | 0,02 GiB |
| **toplam** | | **4,88 GiB (5,23 GB)** |

Uzman sayısına göre (aynı türler): 48 → 4,88 GiB, 40 → 4,19 GiB, 32 → 3,50 GiB. REAP sonuçları şu an 64/48/24 için
var; 40 ya da 32'nin kalitesi ölçülmedi.

## Doğrulama (küçültülmüş model)

`scripts/q3moe_dogrula.py`: Qwen3-MoE, 4 katman, d=256, 4 sorgu / 1 KV kafası, kafa boyu 128, uzman ara boyu 128,
**128 uzman, top-8**, norm_topk_prob, gerçek Qwen sözlüğü (151936). 129,6 milyon parametre. Projenin Türkçe
jsonl dosyalarında 400 adım eğitildi (883 belge; eğitim 101 bin, değerlendirme 21 bin token; belge düzeyinde ayrı).
Sonra **depodaki `reap_qwen3.py` değiştirilmeden** çalıştırıldı (REAP puanları, 48'e budama, `--kaydet 48`).
Sözlük: HF kapalı olduğundan Qwen3 `tokenizer.json`'u llama.cpp'deki gerçek Qwen2 sözlüğünden + Qwen3'ün 26 ek
tokenından kuruldu (`scripts/qwen3_sozluk_kur.py`; llama.cpp'nin resmi test vektörleriyle 47/47 aynı).

| denetim | sonuç |
|---|---|
| kendi PyTorch başvurumuz vs transformers `Qwen3MoeForCausalLM` | max\|Δlogit\| 1,7e-5 (logit std 2,76) |
| REAP -inf maskesi (128) vs fiziksel 48 uzmanlı checkpoint | max\|Δ\| 2,3e-5 |
| `--reap` ile budanmamıştan vs budanmış checkpoint'ten dönüştürme | tüm tensörler bayt bayt aynı |
| llama.cpp'nin resmi `convert_hf_to_gguf.py` çıktısıyla üst veri ve sözlük | fark yok, tensör adları aynı |
| resmi f32 GGUF (llama.cpp qwen3moe grafiği) vs PyTorch | max\|Δ\| 3,1e-5, argmax %100, bit/token aynı |
| **Q3_H128 GGUF vs PyTorch W3A8_H başvurusu** (gömme/lm_head f32) | ort\|Δ\| 4,1e-3 (gürültü tabanı 4,7e-3), argmax %100, bit/token farkı 0,00013 (taban 0,00018) |
| aynı, tek tek üretim yolu (matmul 1 satır) | aynı hata |
| aynı, KV f16 (llama.cpp varsayılanı) | ort\|Δ\| 1,3e-2, argmax %99,7, bit/token +0,0012 |
| dağıtım dosyası (q4_k / q6_k) vs başvuru | bit/token farkı 5e-5; gömme/lm_head nicemlemenin etkisi −0,002 bit/token |
| sözlük: llama.cpp tokenizasyonu vs HF tokenizers (126 Türkçe belge) | 126/126 aynı |

Gürültü tabanı: aynı başvurunun etkinlik girdisine 2^-23 bağıl gürültü eklenmiş hali (int8 yuvarlama sınırındaki
değerlerin çevrilmesi). Ortalama fark ve bit/token farkı tabanın içinde. Tek bir konumda en büyük logit farkı
0,50 (tabanda 0,29); argmax her yerde aynı. Bunu yuvarlama sınırındaki bir değerin top-k seçimini çevirmesine
bağlıyorum, ayrıca denetlemedim.

Küçük modelde REAP 48 bpb'yi %9,6 artırdı (1,199 → 1,314). Bu sayı gerçek model için bir şey söylemez: küçük model
yük dengesi kaybıyla eğitildiği için uzmanlar eşit kullanılıyor.

Ek denetimler:
- **HF'den parça parça indirme** (`--hf-depo … --sil-parca`): 5 parçalı kopya ve sahte indirme ile çıktı, yerel
  dönüştürmeyle bayt bayt aynı; aynı anda en çok 2 parça diskte, sonunda hepsi silinmiş.
- **Türkçe bpb aracı** (`scripts/q3moe_bpb.py` + `llama_cpp/jif_nll.cpp`): REAP ile aynı ölçü (ayraç, kayan pencere,
  UTF-8 bayt). Resmi f32 GGUF ile REAP'in kendi bpb'si birebir çıktı (5,78343 / 5,78343; KV f32 ve f16).
- **Kaggle gövdesi** sahte girdiyle (yerel parçalı kopya, REAP çıktıları, değerlendirme dosyası) uçtan uca çalıştı:
  dönüştürme, resmi `--vocab-only` ile sözlük denetimi (aynı), örnek üretim, llama-bench, eşli bpb.

## Bellek ve hız (tam boy, 8 GB)

Gerçek boyutta (48 katman, 48 uzman, sözlük 151936) rastgele kodlu GGUF; hız ve bellek kodlara bağlı değil.
Makine: 4 çekirdekli Intel Xeon 2,1 GHz bulut VM, AVX-512 VNNI. `llama-bench -t 4 -p 512 -n 128 -r 3`, cgroup bellek
sınırı. Bu gerçek bir 8 GB makine değildir: işletim sisteminin ve diğer uygulamaların payı yok.

| yükleme | sınır | tepe RSS | pp512 | tg128 | pp512 @2048 | tg128 @2048 |
|---|---|---|---|---|---|---|
| mmap + yeniden paketleme (varsayılan) | 8 GB | 8,2 GB* | 97,6 | **16,9** | 49,5 | 9,9 |
| okuyup belleğe al (`-lm none`) | 8 GB | 5,6 GB | 101,9 | 15,8 | 44,7 | 8,3 |
| mmap, yeniden paketleme yok (`--repack 0`) | 8 GB | 5,2 GB | 32,7 | 10,0 | | |
| mmap + yeniden paketleme, önbellek boşaltılmış | 8 GB | 8,2 GB* | 82,2 | 16,2 | | |
| aynı | 6 GB | 6,1 GB* | 89,8 | 16,6 | | |
| okuyup belleğe al (`-lm none`) | 6 GB | 5,2 GB | 82,8 | 15,7 | | |
| mmap + yeniden paketleme | **5 GB** | 5,1 GB* | 100,8 | **17,1** | | |

\* mmap'te dosya sayfaları ve yeniden paketlenmiş kopya birlikte sayılır. Yüklemeden sonra dosya sayfaları
bırakılabildiği için sınır ne olursa olsun RSS sınıra kadar dolar; 5 GB sınırda da ayırma hatası ya da yavaşlama olmadı.
Yani model kendi başına **~5 GB** ile (kısa bağlamda, 640 token) tam hızda çalışıyor. Hız satırları arasındaki farklar
VM'deki ölçüm gürültüsü kadar (±%5–10).

Ne kadar bellek gerekir (48 uzman):
- Ağırlıklar ~4,9 GiB (yeniden paketlenmiş kopya), KV önbelleği (f16) 2048 bağlamda 0,19 GiB, 4096'da 0,38 GiB,
  8192'de 0,75 GiB (q8_0 KV ile yarısı), hesap tamponları ~0,3 GiB. Ölçüm: 5 GB sınırda sorunsuz; 4096 bağlamda tahminen **~5,3–5,6 GB**.
- Windows 11 tek başına 2,5–4 GB kullanır (tahmin; ölçmedim). 8 GB'lık bir makinede kalan 4–5,5 GB bu yüzden **dar**:
  tarayıcı vb. kapalıyken sığar, değilse sayfa dosyasına taşar ve hız çok düşer.
- Rahatlatmak için: bağlamı 2048–4096'da tut; KV'yi q8_0 yap (`-ctk q8_0 -ctv q8_0`); gerekirse 40 uzman
  (−0,7 GiB) ya da 32 uzman (−1,4 GiB), bunların kalitesi REAP ile ölçülmeli.

Hız tahmini: token başına ~1,27 GiB ağırlık okunuyor (8 uzman + dikkat + lm_head). Bu VM'de 16,9 t/s, yani etkin
~21 GiB/s. Dizüstü bellek bant genişliği tek kanalda 15–20, çift kanalda 25–40 GB/s; AVX-512'siz işlemcide AVX2 yolu
çalışır. Tahminim 8 GB'lık bir dizüstünde üretim **8–15 t/s**, istem işleme 30–80 t/s. Gerçek bir dizüstünde
ölçülmedi.

## Kaggle: tam modeli dönüştür ve ölç

`kaggle/qwen3moe_gguf.ipynb` (tek hücre; `kaggle/qwen3moe_gguf_kur.py` üretir). CPU not defteri, Internet On.
Girdi: REAP sonuç veri seti (`reap_puanlari.json` zorunlu; `ozet.json`, `belge_nll_48.npz`) ve REAP'in değerlendirme
dosyası (`ozet.json`'daki adla aranır).

1. llama.cpp `08c00f2` + bu dalın yaması derlenir, `jif_nll` derlenir.
2. Model (`ozet.json`'daki depo, yoksa `Qwen/Qwen3-30B-A3B`) parça parça indirilir, REAP 48 seçimiyle dönüştürülür,
   işi biten parça silinir (indirme ~61 GB, disk tepesi birkaç parça).
3. Resmi dönüştürücünün `--vocab-only` çıktısıyla sözlük denetimi, açgözlü örnek üretim, llama-bench (Kaggle CPU'su).
4. Türkçe bpb, REAP ile aynı pencere ve ölçüyle; `belge_nll_48.npz` varsa belge başına eşli fark ve %95 aralık.
   Bu fark doğrudan "3 bit nicemlemenin maliyeti"dir (REAP 48 bf16'ya göre). `JIFRAF_BELGE=N` ilk N belgeyle sınırlar.

Çıktı: GGUF, `qwen3moe_sonuc.json`, `bpb.json`, `donusum.log`. Süre ölçülmedi (indirme hızına bağlı; dönüştürme bu VM'de
uzman matrisi başına ~0,1 sn, ~7000 matris).

## Yapılmayanlar

- Gerçek Qwen3-30B-A3B ağırlıkları ve REAP puanlarıyla dönüştürme, gerçek modelin Türkçe bpb'si ve 3 bitin kalite
  maliyeti: ortam HF ve Kaggle'a erişemiyor; Kaggle not defterine bırakıldı.
- Gerçek bir 8 GB Windows makinesinde ölçüm; Arm'da hız.
- GPTQ: bu yol RTN. GPTQ ile kalite kaybı azalabilir; kalibrasyon için tam model gerekir.

## Dosyalar

- `scripts/jif2gguf.py`: `--hf DIZIN` ya da `--hf-depo Qwen/Qwen3-30B-A3B [--sil-parca]`, `--reap reap_puanlari.json --uzman 48`, `--gomme-tip`, `--cikis-tip`.
- `scripts/q3moe_dogrula.py`: küçültülmüş modelde uçtan uca doğrulama (sonuç `raporlar/nicem_gguf_qwen3moe_dogrula.json`).
- `scripts/q3moe_bpb.py`, `llama_cpp/jif_nll.cpp`: GGUF ile REAP'le aynı Türkçe bpb.
- `scripts/qwen3_sozluk_kur.py`: Qwen3 sözlüğünü llama.cpp'deki Qwen2 sözlüğünden kurar (çevrimdışı test için).
- `kaggle/qwen3moe_gguf_kur.py` → `kaggle/qwen3moe_gguf.py`, `kaggle/qwen3moe_gguf.ipynb` (gövde `kaggle/qwen3moe_gguf_govde.py`).
- `raporlar/qwen3moe_olcum/`: bellek ve hız ölçümlerinin ham çıktıları (`llama_cpp/olc_bellek.py`).
