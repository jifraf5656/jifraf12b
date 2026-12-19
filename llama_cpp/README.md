# llama.cpp: JIFRAF W3A8_H (Q3_H128) desteği

Bu dizin, GPTQ ile 3 bit nicemlenmiş JIFRAF modellerini llama.cpp'de çalıştırmak için gerekenleri içerir.

- `llama-cpp-jifraf-w3h128.patch`: llama.cpp `08c00f2` (master, 2026-12-15) üstüne yama.
  - `GGML_TYPE_Q3_H128` (160): ağırlık; 128'lik blok, 52 bayt (3,25 bit/ağırlık): fp16 ölçek `d`, int16 sıfır noktası `z`,
    3 bitlik kodlar (2 bit + 1 bit düzlem). Değer `(q - z) * d`. Hadamard-128 döndürmesi ağırlığa gömülüdür.
  - `GGML_TYPE_Q8_H128` (161): etkinlik; çalışma sırasında satır başına Hadamard-128 + simetrik int8 (satır absmax/127).
    `mul_mat` ve `mul_mat_id` bu dönüşümü satırı bölmeden yapar.
  - Etkinlik satırı bir kez döndürülür (blok başına tek Hadamard, ara sonuç önbellekte); sonuç başvuru
    nicemleyicisiyle bit bit aynıdır.
  - CPU matmul: ağırlıklar yüklenirken 8 satır serpiştirilerek yeniden paketlenir (`block_q3_h128x8`, Q4_0'ın repack
    yolu gibi; `CPU_REPACK` tamponu). GEMV/GEMM çekirdekleri: AVX-512 VNNI (8 etkinlik satırı birlikte), AVX2 (VNNI
    varsa `dpbusd`), Arm NEON `dotprod` (`sdot` şerit) ve genel C yolu. `mul_mat_id` (MoE) satırları uzman başına
    gruplar. Yeniden paketlenemeyen ağırlıklar için satır nokta çarpımı (AVX2, NEON, skaler) kalır.
    Başka arka uç (CUDA, Metal, Vulkan) yok.
  - `jifraf` mimarisi (`src/models/jifraf.cpp`): GQA, q/k RMSNorm, NEOX RoPE, SwiGLU; baştaki yoğun katmanlar,
    sigmoid yönlendirme + `exp_probs_b` (expert_bias), seçilen ağırlıkların toplamla normalleştirilmesi, ortak uzman,
    isteğe bağlı çıktı bias'ı.
- `jif_logits.cpp`: token dizilerinin logitlerini döken küçük araç (PyTorch karşılaştırması için).
- `jif_nll.cpp`: kayan pencere değerlendirmesi için hedef token log-olasılıkları (`scripts/q3moe_bpb.py` kullanır).
- Qwen3-MoE (Qwen3-30B-A3B ve REAP ile budanmış hali) için yamada mimari değişikliği yok: llama.cpp'nin kendi
  `qwen3moe` grafiği (softmax yönlendirme, top-k, `norm_topk_prob`) Q3_H128 ağırlıklarla çalışır.
- `olc_bellek.py`: llama-bench'i cgroup bellek sınırı altında çalıştırıp hız ve tepe belleği ölçer.
- `testler/`: çekirdek testleri ve ölçümler (aşağıda).

## Kurulum

```
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp && git checkout 08c00f2
git apply ../jifraf12b/llama_cpp/llama-cpp-jifraf-w3h128.patch
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF
cmake --build build -j --target llama llama-cli llama-bench llama-quantize
g++ -O2 -std=c++17 ../jifraf12b/llama_cpp/jif_logits.cpp -Iinclude -Iggml/include -Lbuild/bin \
    -lllama -lggml -lggml-base -Wl,-rpath,$PWD/build/bin -o build/bin/jif_logits
g++ -O2 -std=c++17 ../jifraf12b/llama_cpp/jif_nll.cpp -Iinclude -Iggml/include -Lbuild/bin \
    -lllama -lggml -lggml-base -Wl,-rpath,$PWD/build/bin -o build/bin/jif_nll
```

## Dönüştürme

```
python scripts/jif2gguf.py --llama-cpp LLAMA_DIZINI --ckpt model.pt --cikis model.gguf [--spm sozluk.model]
```

`model.pt` = `torch.save({"cfg": asdict(cfg), "sd": model.state_dict(), "logit_bias": None})`; `sd` GPTQ/QAT sonrası
QLinG (`w`, `s`, `z`) ve QBank (`w1..`, `s1..`, `z1..`) tamponlarını içermelidir. Tam duyarlıklı bir modeli `--rtn` ile
dönüştürücüde RTN W3A8_H'ye çevirmek de mümkündür.

### Qwen3-MoE (budanmış Qwen3-30B-A3B)

```
# budanmış checkpoint (reap_qwen3.py --kaydet 48 çıktısı)
python scripts/jif2gguf.py --llama-cpp LLAMA_DIZINI --hf budanmis_48 --cikis qwen3_48_q3.gguf
# budanmamış checkpoint + REAP puanları; parçalar HF'den gerektikçe indirilir ve işi bitince silinir
python scripts/jif2gguf.py --llama-cpp LLAMA_DIZINI --hf /tmp/qwen3 --hf-depo Qwen/Qwen3-30B-A3B --sil-parca \
    --reap reap_puanlari.json --uzman 48 --cikis qwen3_48_q3.gguf
```

Dikkat ve uzman ağırlıkları RTN W3A8_H (Q3_H128); router ve normlar F32; gömme `--gomme-tip` (varsayılan q4_k),
lm_head `--cikis-tip` (varsayılan q6_k). Doğrulama: `scripts/q3moe_dogrula.py` (küçültülmüş model, internet gerekmez),
Türkçe bpb: `scripts/q3moe_bpb.py`, Kaggle: `kaggle/qwen3moe_gguf.ipynb`. Ayrıntılar `raporlar/nicem_gguf_qwen3moe.md`.

## Çekirdek testleri

`testler/test_q3h.cpp`: Q8_H128 nicemleyicisinin başvuruyla bit bit aynılığı, satır nokta çarpımının tam (double)
başvuruya göre hatası, yeniden paketlenmiş `mul_mat` (1-33 satır, 1/3/4 iş parçacığı) ve `mul_mat_id` sonuçlarının
paketlenmemiş yolla karşılaştırması.

```
g++ -O2 -std=c++17 ../jifraf12b/llama_cpp/testler/test_q3h.cpp -Iggml/include -Lbuild/bin -lggml -lggml-base \
    -lggml-cpu -Wl,-rpath,$PWD/build/bin -o build/bin/test_q3h && build/bin/test_q3h
```

Arm donanımı olmadan NEON yolu iki türlü denetlenir: (1) `clang --target=aarch64-linux-gnu
-march=armv8.2-a+dotprod` ile derleme (çekirdekte beklenen sayıda `sdot`), (2) aynı kaynak kodunun x86'da
`neon_emu.h` (kullanılan NEON komutlarının ACLE tanımına uygun skaler karşılıkları) ile derlenip çalıştırılması:

```
python ../jifraf12b/llama_cpp/testler/neon_kod_cikar.py . /tmp/neon && cp ../jifraf12b/llama_cpp/testler/neon_emu.h /tmp/neon/
gcc -O1 -mf16c -I/tmp/neon -Iggml/include -Iggml/src ../jifraf12b/llama_cpp/testler/test_neon_quants.c \
    -Lbuild/bin -lggml-base -lggml-cpu -lggml -lm -Wl,-rpath,$PWD/build/bin -o /tmp/neon/tq && /tmp/neon/tq
g++ -O1 -mf16c -std=c++17 -I/tmp/neon -Iggml/include -Iggml/src ../jifraf12b/llama_cpp/testler/test_neon_repack.cpp \
    -Lbuild/bin -lggml-base -lggml-cpu -lggml -lm -Wl,-rpath,$PWD/build/bin -o /tmp/neon/tr && /tmp/neon/tr
```

Gerçek Arm işlemcide hız ölçülmedi.
