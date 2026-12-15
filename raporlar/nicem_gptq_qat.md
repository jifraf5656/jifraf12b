# JIFRAF-2B W3A8 + Hadamard-128: GPTQ ve kısa QAT (15 Aralık 2026)

## Sorun
RTN 3 bit (W3A8_H: grup 128 asimetrik, MSE kırpma, Hadamard-128, A8 token başı) 2B'de yaklaşık +0,16 bpb kaybettiriyor.

## Eklenenler (dal `nicem-w3a8-gptq-qat`, tpu-2b'den)
- `scripts/nicem_gptq.py`
  - **GPTQ**: blok blok ve blok içinde gerçek sıralı (qkv → wo → w1,w3 → w2). Hessian, katmanın gerçekten gördüğü
    girdiden: x@H sonra A8 (yani W3A8_H yolu). Grup parametreleri grubun başında, hata ile güncellenmiş ağırlıktan,
    RTN ile aynı MSE kırpma ızgarasıyla seçilir. %1 sönüm, isteğe bağlı `--act-order` (sabit gruplar).
  - **Kısa QAT**: GPTQ çıktısından başlar; STE yuvarlama, A8 de STE ile döngüde; kayıp tam duyarlıklı öğretmene KL
    (bilgi damıtma). `hepsi` = gizli ağırlık + grup ölçeği, `olcek` = yalnız ölçek (büyük modelde CPU belleği dostu).
  - Çıktı biçimi `nicem2b.QLin` ile birebir aynı (aynı ileri geçiş, aynı ölçü yolu).
- `scripts/nicem2b.py`: Kaggle kod paketindeki dosya (düz dosya olarak ilk kez) + konf sonekleri
  `_GPTQ`, `_GPTQ_QAT`, `_GPTQ_QATS` ve `d_rtn` (aynı biçimin RTN'sine göre eşli fark, %95 bootstrap).
  Kalibrasyon/QAT belgeleri değerlendirme belgelerinden (ilk `--n`) sonra gelen ayrık belgelerdir. Soneksiz
  konfların davranışı değişmedi.
- `scripts/nicem_kucuk.py`: küçük model CPU testi.
- `kaggle/jifraf2b_nicem_gptq.(py|ipynb)`: eski nicem koşucusunun aynısı, yeni kod paketiyle;
  `fp,W3A8_H,W3A8_H_GPTQ,W3A8_H_GPTQ_QATS` koşar (`JIFRAF_NICEM_KONF`, `JIFRAF_QAT_ADIM`, `JIFRAF_KALIB_N` ile
  değişir). Kaggle'da henüz koşturulmadı.

MoE notu: eski `nicem2b.uygula` gibi yalnız `nn.Linear` olan wq/wk/wv/wo/w1/w2/w3 nicemlenir; banka düzenli uzmanlar
(faz 2) kapsam dışı. Faz 1 yoğun kaydı için tam kapsam.

## Küçük model CPU testi
Bu ortamda Hugging Face kapalı olduğu için Qwen3-0.6B yerine aynı mimari sınıfta (JifrafLM qwen3_yogun) küçük bir
model CPU'da sıfırdan eğitildi: bayt düzeyi sözlük, d=256, 6 katman, FFN 768, 4,85 M parametre. Veri: JIFRAF Duet
Türkçe JSONL metinleri (eğitim 136 KB, erken durdurma için ayrı izleme kümesi, değerlendirme 91 belge / 26,7 KB,
eğitimde, kalibrasyonda ve QAT'te görülmedi). Ölçü nicem2b ile aynı (eq0.kayan_olc, pencere 256 / adım 128,
belge düzeyi eşli bootstrap 2000). GPTQ: 128 × 256 bayt kalibrasyon. QAT: 300 adım, B=8, KD, `hepsi`.

| konf | bpb | Δ fp | %95 | Δ RTN (W3A8_H) | %95 |
|---|---|---|---|---|---|
| fp | 2,2359 | | | | |
| W3A8 (RTN, Hadamard yok) | 2,2483 | +0,0124 | [0,0068; 0,0179] | | |
| W3A8_H (RTN) | 2,2490 | +0,0131 | [0,0074; 0,0187] | | |
| W3A8_H_GPTQ | 2,2349 | −0,0009 | [−0,0039; 0,0019] | −0,0141 | [−0,0194; −0,0087] |
| W3A8_H_GPTQ_QAT | 2,2365 | +0,0006 | [−0,0019; 0,0031] | −0,0126 | [−0,0181; −0,0066] |

Okuma:
- GPTQ, RTN kaybının tamamını geri aldı; RTN'ye göre fark %95 aralığında sıfırı dışlıyor.
- QAT'in GPTQ'ya ek katkısı yok (+0,0015, ölçüm gürültüsü düzeyinde). Kural gereği bunun için yeni deney açılmadı.
- Sınır: küçük modelde RTN kaybı yalnız +0,013 (2B'de +0,16) ve aktivasyon tepe/medyan oranı ~12; yani 2B'deki sorun
  burada tam üretilmedi. Mutlak büyüklük için asıl ölçü 2B faz 1 kaydında `kaggle/jifraf2b_nicem_gptq` koşusudur.

Yeniden üretim: `python scripts/nicem_kucuk.py --jsonl <türkçe jsonl'ler> --out OUT --egit-adim 450`
(kod paketi `jifraf12b/` ve `scripts/eq0.py` ile birlikte; kaggle betiğindeki CODE_B64 açılarak elde edilir).
