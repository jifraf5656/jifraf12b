# GPTQ'nun faz 2 banka düzenli MoE uzmanlarına genişletilmesi

Kod: `scripts/nicem_moe.py` (yöntem), `scripts/nicem_moe_kucuk.py` (CPU testi). Biçim `nicem_gptq.py` ile aynı:
W3A8 + Hadamard-128, grup-128 asimetrik 3 bit, MSE kırpma ızgarası, token başı int8 aktivasyon.

## Sorun

- Önceki GPTQ yalnız `nn.Linear` katmanları nicemliyordu; banka düzenli uzmanlar (w1,w3 `(E,D,H)`, w2 `(E,H,D)`) hiç nicemlenmiyordu.
- Uzman başına Hessian yalnız o uzmana yönlendirilen tokenlerden gelir. Seyrek seçilen uzman az token görür: Hessian düşük ranklı ve gürültülü olur, GPTQ hatayı birkaç yöne fazla uydurur.
- Kenar durumu: `nicem_gptq.gptq` köşegeni sıfır olan sütunları sıfırlıyor. Kalibrasyonda hiç seçilmeyen bir uzmana doğrudan uygulansaydı ağırlıklarının tamamı sıfırlanırdı.

## Yöntem

- **Uzman başına GPTQ, gerçek sıralı:** blok içinde qkv → wo → (w1, w3 her uzman için) → w2. w2'nin Hessian'ı, nicemlenmiş w1/w3'ün ürettiği ara aktivasyondan kurulur.
- **`rota`:** yalnız yönlendirilen tokenler. Hiç token görmeyen uzman RTN'ye düşer (sıfırlanmaz).
- **`paylas` (varsayılan, önerilen):** zorlanmış yönlendirme Hessian'ına büzülme.
  `H_e = (n_e·H_rota + λ·n_in·H_zorla) / (n_e + λ·n_in)`, token başı ortalamalar, `n_in` = girdi boyutu, λ = 1.
  - w1/w3: `H_zorla` = katmanın tüm MoE girdisinin Hessian'ı (tüm uzmanlar paylaşır, ek ileri geçiş gerekmez).
  - w2: `H_zorla` = uzmanın, ortak ve düzgün seçilmiş `zorla_n` (4096) tokenlik alt kümede ürettiği ara aktivasyon; yani yönlendirme bu tokenler için zorlanır.
  - Sık uzmanda `n_e` büyük olduğundan ağırlık kendi verisinde kalır; seyrek uzmanda boşluğu katman geneli doldurur.
- **`genislet=K'` (isteğe bağlı):** zorlanmış küme, uzmanın yönlendiricinin ilk K' seçiminde olduğu tokenlerle sınırlanır (sıfır tokenli uzmanlar için daha yakın dağılım).
- **`zorla`:** yalnız zorlanmış Hessian (karşılaştırma için).
- Yönlendirme `yonlendir()` içinde ayrıktır; faz 2'nin softmax + norm_topk_prob yönlendiricisi için yalnız bu işlev değişir.

## Test düzeni (CPU)

6 katman, d 256, yoğun FFN 1024 → 8 dilim × 8 kopya = 64 uzman × 128, top-8, paylaşılan uzman yok, Drop-Upcycling r = 0,2
(faz 2 planının küçük kopyası). Veri bölümü önceki işle aynı (477 eğitim, 91 değerlendirme belgesi). Upcycle eşdeğerlik
testi geçti (sıfır yönlendirici, max |Δlogit| 1,0e-5). Kalibrasyon 128 × 256 = 32.768 token. bpb farkları eşleşik, %95 önyükleme aralığı.

## Sonuçlar

### Dengeli yönlendirme (`--oncelik 0.5 --bias-hiz 1e-3`)

Uzman başına kalibrasyon atama sayısı min / medyan / maks: 3239 / 4074 / 5705. Seyrek uzman oluşmadı.

| Yöntem | bpb | fp'ye göre | RTN'ye göre |
|---|---|---|---|
| fp | 2,3030 | | |
| W3A8_H RTN | 2,3202 | +0,0173 [0,0066; 0,028] | |
| GPTQ rota | 2,2994 | −0,0035 | −0,0208 [−0,0316; −0,0101] |
| GPTQ paylas | 2,2986 | −0,0044 | −0,0217 [−0,0321; −0,0115] |

paylas − rota: −0,0009 [−0,0063; 0,0046] (gürültü).

### Dengesiz yönlendirme (`--oncelik 0.1 --bias-hiz 0`, yalnız aux kaybı)

Uzman başına atama min / medyan / maks: 3 / 1784 / 32.428 (ortalama 4096). n < 128: 49 uzman, n < 256: 68 uzman
(katman başı 40, 17, 6, 2, 1, 2), n = 0: 0, ölü (pay < 0,1/64): 91 / 384.

| Yöntem | bpb | fp'ye göre | RTN'ye göre |
|---|---|---|---|
| fp | 2,4085 | | |
| W3A8_H RTN | 2,4289 | +0,0204 [0,0102; 0,0314] | |
| GPTQ rota | 2,4054 | −0,0031 | −0,0235 [−0,0341; −0,013] |
| GPTQ paylas | 2,4048 | −0,0037 | −0,0241 [−0,0341; −0,0137] |

paylas − rota: −0,0006 [−0,007; 0,006] (gürültü). Yalnız seyrek uzmanlar (n < 256) nicemlendiğinde bütün farklar
±0,001 bpb içinde: bu uzmanlar değerlendirmede yönlendirilen tokenlerin yalnız ~%0,4'ünü alıyor (1,28 M'de 5.057).

Uzman başına bağıl çıktı hatası (ayrı tutulan veri, fp girdi ve fp yönlendirme; ortalama, parantezde token ağırlıklı):

| Kalibrasyon n | uzman | RTN | rota | paylas | zorla | paylas λ=0,25 | paylas λ=4 |
|---|---|---|---|---|---|---|---|
| n < 128 | 49 | %3,91 | %1,32 (1,04) | **%0,87 (0,79)** | %1,36 | %0,78 (0,70) | %1,06 (0,97) |
| 128 ≤ n < 256 | 19 | %4,36 | %0,92 | **%0,85** | %1,55 | %0,78 | %1,01 |
| 256 ≤ n < 1024 | 62 | %4,53 | %1,08 | %1,07 | %1,84 | %1,04 | |
| n ≥ 1024 | 254 | %4,56 | %1,53 | %1,53 | %1,97 | %1,53 | |

Süre (CPU): rota 80 sn, paylas 87 sn.

### Ek doğrulama

Sıfır tokenli uzmanlar (duman modeli, 336 uzman): rota'da RTN'ye düşüyor, paylas'ta zorlanmış Hessian'la GPTQ
uygulanıyor; hiçbirinde w1 sıfırlanmıyor. `genislet=16` yolu çalışıyor.

## Sonuç

- Uzman başına GPTQ, RTN'nin kaybını tamamen geri alıyor (her iki koşuda ~−0,02 bpb, aralık sıfırı içermiyor).
- `paylas`, seyrek uzmanların çıktı hatasını rota'ya göre yaklaşık üçte bir düşürüyor, sık uzmanlara zarar vermiyor.
  Yalnız zorlanmış Hessian (`zorla`) sık uzmanlarda kötü; harmanlama gerekli.
- bpb'ye etkisi bu modelde gürültü düzeyinde, çünkü seyrek uzmanlar az token alıyor. Önceki kurala uygun olarak
  λ için ek deney açılmadı; varsayılan λ = 1 kaldı (tek testte λ = 0,25 biraz daha iyi).

## Ölçülemeyenler

- Gerçek faz 2 modeli: faz 2 MoE kaydı için PyTorch yükleyicisi yok (mt2jif yalnız yoğun). Faz 2 softmax yönlendirici
  kullanıyor, test modeli sigmoid; fark `yonlendir()` içinde ayrık ama faz 2 sürümü yazılıp sınanmadı.
- Seyrek uzmanların bpb etkisi gürültünün altında; büyük modelde ve daha uzun değerlendirmede ölçülmeli.
- Küçük eğitim verisi yüzünden MoE aşırı uyuyor (son durum kullanıldı); 2B ölçeğindeki aykırı değerler burada yok.
- n = 0 durumu yalnız duman testinde (rastgele model) sınandı.
