# llama.cpp: JIFRAF W3A8_H (Q3_H128) desteği

Bu dizin, GPTQ ile 3 bit nicemlenmiş JIFRAF modellerini llama.cpp'de çalıştırmak için gerekenleri içerir.

- `llama-cpp-jifraf-w3h128.patch`: llama.cpp `08c00f2` (master, 2026-12-15) üstüne yama.
  - `GGML_TYPE_Q3_H128` (160): ağırlık; 128'lik blok, 52 bayt (3,25 bit/ağırlık): fp16 ölçek `d`, int16 sıfır noktası `z`,
    3 bitlik kodlar (2 bit + 1 bit düzlem). Değer `(q - z) * d`. Hadamard-128 döndürmesi ağırlığa gömülüdür.
  - `GGML_TYPE_Q8_H128` (161): etkinlik; çalışma sırasında satır başına Hadamard-128 + simetrik int8 (satır absmax/127).
    `mul_mat` ve `mul_mat_id` bu dönüşümü satırı bölmeden yapar.
  - CPU nokta çarpımı: AVX2 (VNNI varsa `dpbusd`) ve skaler yol. Başka arka uç (CUDA, Metal, Vulkan) yok.
  - `jifraf` mimarisi (`src/models/jifraf.cpp`): GQA, q/k RMSNorm, NEOX RoPE, SwiGLU; baştaki yoğun katmanlar,
    sigmoid yönlendirme + `exp_probs_b` (expert_bias), seçilen ağırlıkların toplamla normalleştirilmesi, ortak uzman,
    isteğe bağlı çıktı bias'ı.
- `jif_logits.cpp`: token dizilerinin logitlerini döken küçük araç (PyTorch karşılaştırması için).
- `olc_bellek.py`: llama-bench'i cgroup bellek sınırı altında çalıştırıp hız ve tepe belleği ölçer.

## Kurulum

```
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp && git checkout 08c00f2
git apply ../jifraf12b/llama_cpp/llama-cpp-jifraf-w3h128.patch
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF
cmake --build build -j --target llama llama-cli llama-bench llama-quantize
g++ -O2 -std=c++17 ../jifraf12b/llama_cpp/jif_logits.cpp -Iinclude -Iggml/include -Lbuild/bin \
    -lllama -lggml -lggml-base -Wl,-rpath,$PWD/build/bin -o build/bin/jif_logits
```

## Dönüştürme

```
python scripts/jif2gguf.py --llama-cpp LLAMA_DIZINI --ckpt model.pt --cikis model.gguf [--spm sozluk.model]
```

`model.pt` = `torch.save({"cfg": asdict(cfg), "sd": model.state_dict(), "logit_bias": None})`; `sd` GPTQ/QAT sonrası
QLinG (`w`, `s`, `z`) ve QBank (`w1..`, `s1..`, `z1..`) tamponlarını içermelidir. Tam duyarlıklı bir modeli `--rtn` ile
dönüştürücüde RTN W3A8_H'ye çevirmek de mümkündür.
