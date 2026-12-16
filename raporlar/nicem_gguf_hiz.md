# Q3_H128 llama.cpp çekirdeği: yeniden paketleme ve hız

Dal: `nicem-gguf-w3h128-hiz` (`nicem-gguf-w3h128` üstüne). Yama hâlâ llama.cpp `08c00f2` üstüne temiz uygulanıyor
(`llama_cpp/llama-cpp-jifraf-w3h128.patch`). GGUF biçimi değişmedi; eski dosyalar olduğu gibi çalışır.

## Ne değişti

- **Etkinlik Hadamard'ı satır başına bir kez.** Q8_H128 nicemleyicisi her bloğu iki kez döndürüyordu (bir kez absmax
  için, bir kez yuvarlama için). Artık satır bir kez döndürülüp ara bellekte tutuluyor; FWHT-128, absmax ve yuvarlama
  AVX2/NEON ile. Sonuç başvuru nicemleyicisiyle bit bit aynı (aynı kelebek sırası, aynı bölme, en yakın çifte
  yuvarlama). Başvuru (`quantize_row_q8_h128_ref`) de tek döndürmeye geçti; sonucu değişmedi.
- **Yeniden paketlenmiş GEMV/GEMM** (Q4_0'ın repack yolu gibi, `CPU_REPACK` tamponu). Ağırlıklar yüklenirken 8 satır
  serpiştiriliyor: `block_q3_h128x8` (416 bayt = 8 × 52, boyut aynı). Bir 32 baytlık vektör 8 satırın her birinden
  4 ardışık girdiyi tutar; etkinlikten 4 bayt yayılıp tek `dpbusd`/`sdot` 8 satırın hepsine 4 çarpma-toplama yapar.
  Sıfır noktası düzeltmesi blok başına tamsayıyla tam (`Σq·a − z·Σa`), ölçekler blok sonunda.
  - AVX-512 VNNI: bir zmm iki vektörü açar, 8 etkinlik satırı birlikte (istem işleme).
  - AVX2 (VNNI varsa `dpbusd`, yoksa `maddubs`).
  - Arm NEON `dotprod`: `sdot` şerit komutu, 16 baytlık etkinlik yüklemesiyle 4 vektör.
  - Genel C yolu (yukarıdakiler yoksa).
  - Az satırda (üretim) her satır 2-4 bağımsız toplayıcıya bölünüyor (çarpma gecikmesi) ve ağırlıklar 10 blok önden
    getiriliyor (bu makinede ön getirme olmadan bellek hızı ~25 GB/s'de kalıyordu, onunla ~35 GB/s).
  - `mul_mat` ve `mul_mat_id` (MoE): etkinlik satırları bir kez nicemlenir, uzman başına gruplanır.
- Yeniden paketlenemeyen ağırlıklar için satır nokta çarpımı kaldı; o da tamsayı düzeltmeye ve NEON yoluna kavuştu.

## Doğruluk

`gguf_dogrula.py` aynı ayarlarla (Duet metinleri, d256 L4, 4 iş parçacığı, tohum 0) hem eski hem yeni derlemeyle
koşuldu. PyTorch tarafı iki koşuda ve özgün raporda birebir aynı; fark yalnızca llama.cpp tarafında. Yeni çekirdek
küçük modellerdeki ağırlıkları da yeniden paketliyor, yani test yeni yolu kullanıyor.

| model | derleme | max\|Δ\| | ort\|Δ\| | argmax aynı | Δbpb (toplu / tek tek) | gürültü tabanı max\|Δ\| / ort\|Δ\| |
|---|---|---|---|---|---|---|
| yoğun RTN | eski | 0,084 | 0,0069 | %99,76 | −0,00010 / +0,00011 | 0,105 / 0,0090 |
| | yeni | 0,096 | 0,0069 | %99,63 | −0,00001 / +0,00015 | |
| yoğun GPTQ | eski | 0,092 | 0,0071 | %99,85 | −0,00005 / +0,00017 | 0,124 / 0,0090 |
| | yeni | 0,107 | 0,0071 | %99,83 | +0,00013 / −0,00004 | |
| yoğun GPTQ+QAT | eski | 0,106 | 0,0073 | %99,78 | −0,00011 / +0,00021 | 0,116 / 0,0090 |
| | yeni | 0,088 | 0,0071 | %99,80 | −0,00016 / −0,00021 | |
| MoE GPTQ | eski | 1,54 | 0,0042 | %99,76 | +0,00008 / −0,00046 | 0,949 / 0,0034 |
| | yeni | 1,54 | 0,0042 | %99,78 | −0,00012 / −0,00059 | |

Yeni çekirdeğin farkı eskisiyle aynı düzeyde ve yoğun modellerde gürültü tabanının altında; |Δbpb| ≤ 0,0006.
MoE'deki tek büyük max\|Δ\| (1,54) eski çekirdekte de aynı. Tüm sayılar: `raporlar/nicem_gguf_dogrula_repack.json`.

Çekirdek testleri (`llama_cpp/testler/`, nasıl çalıştırılacağı `llama_cpp/README.md`'de):
nicemleyici başvuruyla bit bit aynı (180 satır); yeniden paketlenmiş `mul_mat` (480 durum: K 128-2560, 8-136 satır,
1-33 etkinlik satırı, 1/3/4 iş parçacığı) ve `mul_mat_id` (40 durum) paketlenmemiş yolla göreli 7e-7 içinde.
AVX-512 VNNI, yalnız AVX2 (VNNI yok) ve zorlanmış genel yol derlemelerinin üçü de geçti.

### Arm NEON nasıl denetlendi

Arm donanımı ve öykünücü (qemu) yok; kurulumu bu ortamda yapılamadı. İki denetim yapıldı:
1. `clang --target=aarch64-linux-gnu -march=armv8.2-a+dotprod` ile `quants.c`, `repack.cpp`, `ggml-quants.c` hatasız
   derlendi; GEMM işlevinde beklenen sayıda (640) `sdot` var.
2. Aynı kaynak kodu (dosyalardan olduğu gibi kopyalanıyor) x86'da, kullanılan NEON komutlarının ACLE tanımına uygun
   skaler karşılıklarıyla (`testler/neon_emu.h`) derlenip çalıştırıldı: NEON nicemleyici başvuruyla bit bit aynı,
   NEON nokta çarpımı ve 1-4 satırlık NEON GEMM tam sonuca göreli 1e-7 içinde.

**Ölçülmeyen:** gerçek bir Arm işlemcide hız ve uçtan uca `gguf_dogrula.py`. Öykünme, derleyicinin Arm'daki kod
üretimini ve bellek davranışını sınamaz.

## Hız

Özgün rapordakiyle aynı llama-bench ayarları: `llama-bench -m MODEL -t 4 -lm none -o json -p 512 -n 128 -d 0,2048 -r 3`
(yoğun Q3 için ayrıca `-lm mmap`). Aynı sentetik GGUF'lar (gerçek boyut, rastgele kod; sözlük 64k, gömme ve lm_head
f32). Aynı makine: 4 çekirdekli Intel Xeon 2,3 GHz bulut VM, AVX-512 VNNI, 15 GB RAM. Eski ve yeni derleme her model
için arka arkaya koşuldu. Bu sefer cgroup bellek sınırı kullanılmadı (hız ölçümünü etkilemiyordu: özgün koşularda
sınıra hiç dayanılmamıştı); tepe RSS süreçten ölçüldü. t/s, 3 tekrar ortalaması.

| model | derleme | tepe RSS (MB) | pp512 | tg128 | pp512 @2048 | tg128 @2048 |
|---|---|---|---|---|---|---|
| yoğun 0,57B Q3_H128 | eski | 1226 | 251 | 41,3 | 152 | 20,2 |
| | **yeni** | 1226 | **696** | **77,3** | **253** | **21,7** |
| yoğun Q4_0 (karşılaştırma) | eski | 1292 | 692 | 72,0 | 249 | 21,4 |
| MoE 2,42B Q3_H128 | eski | 1968 | 225 | 38,8 | 145 | 18,6 |
| | **yeni** | 1969 | **610** | **68,8** | **242** | **20,0** |
| MoE Q4_0 | eski | 2309 | 330 | 51,3 | 188 | 19,0 |
| twin2b 2,51B Q3_H128 | eski | 1696 | 315 | 45,7 | 244 | 45,4 |
| | **yeni** | 1705 | **946** | **79,8** | **492** | **56,2** |
| yoğun Q3_H128, mmap | eski | 1226 | 239 | 38,2 | 150 | 19,0 |
| | yeni | 1391 | 731 | 75,2 | 253 | 21,6 |

- Q3_H128 artık Q4_0 ile aynı hızda ya da daha hızlı: yoğun modelde istem işleme Q4_0'ın %101'i (önce %36),
  üretim %107'si (önce %57); MoE'de istem %185, üretim %134. Eski çekirdeğe göre istem 2,7-3,0 kat, üretim 1,7-1,9 kat.
- Üretim ölçümü bu VM'de dalgalı. Q4_0 kodu iki derlemede aynı olduğu hâlde yeni derlemedeki Q4_0 koşusu 91,5 ± 7,7
  verdi. Yoğun modelde üretim ayrıca 5 tekrarla iki kez daha karşılaştırıldı: Q3_H128 73,6 ve 78,6; Q4_0 72,4 ve 73,0.
  Yani üretimde "Q4_0 düzeyi" demek doğru, "Q4_0'dan %7 hızlı" demek fazla kesin olur.
- **Bu makinede Q4_0 Intel AMX yolunu kullanıyor** (llama.cpp Q4_0 ağırlıklarını AMX tamponuna koyuyor). AMX'siz bir
  x86'da Q4_0 olağan repack yoluna düşer; burada yapılan tekil matmul ölçümünde Q3_H128 o yoldan da hızlıydı (1024 × 3072,
  tek satır 42 µs'ye 127 µs; 512 satır 3,1 ms'ye 6,4 ms), ama tam model bu karşılaştırmayla ölçülmedi.
- MoE Q4_0 burada yavaş kalıyor; AMX yolunun uzman matrislerinde (`mul_mat_id`) ne yaptığını incelemedim.
- Bellek: `-lm none` ile tepe RSS değişmedi. `-lm mmap` ile 1226'dan 1391 MB'a çıktı: yeniden paketleme ağırlıkların
  bir kopyasını RAM'de tutuyor, eşlenen dosya sayfaları da sayılıyor. mmap'in bellek avantajı gerekiyorsa yeniden
  paketleme kapatılabilir (`llama-bench --repack 0`, llama-cli `--no-repack`); o zaman satır nokta çarpımı kullanılır
  (o yolun hızını ayrıca ölçmedim).
- Uzun bağlamda (@2048) dikkat baskın olduğu için fark küçük; twin2b'de üretim yine 45'ten 56'ya çıktı.

Tüm koşular: `raporlar/nicem_gguf_hiz.json`.
