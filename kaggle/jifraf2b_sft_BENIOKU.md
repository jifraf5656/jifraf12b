# JIFRAF-2B sohbet SFT hattı

Faz 1 yoğun kaydını (MaxText, Qwen3-0.6B gövdesi, 64K SentencePiece sözlüğü) Türkçe sohbet modeline çevirir.
Veri: Kaggle `newaff/jifraf2b-sft-tr-veri` içindeki `sohbet_tr.jsonl` (~15,7 bin) ve `ajan_json_tr.jsonl` (~7,8 bin).
Kayıp yalnız asistan tokenlarında hesaplanır.

İki yol var, ikisi de tek tıkla çalışan Kaggle defteri:

| Defter | Donanım | Yöntem | Çıktı |
|---|---|---|---|
| `kaggle/jifraf2b_sft.ipynb` | TPU v5e-8 | MaxText tam SFT (Muon) | `sft_cikti/sft_hf`, `sft_cikti/deger` |
| `kaggle/jifraf2b_sft_t4.ipynb` | GPU T4 | LoRA r=64 (PyTorch + peft) | `sft_lora_cikti/sft_hf`, `sft_lora_cikti/deger` |

## Sohbet şablonu (`sablon.py`)

```
[sep] <|system|> {sistem} <|end|> <|user|> {soru} <|end|> <|assistant|> {cevap} <|end|> <|user|> ...
```

- `[sep]`, faz 1 ön eğitimindeki belge ayracıdır (tok_64k'nin bos'u). Ön eğitimde her belge bundan sonra başlıyordu.
- Rol işaretleri ve `<|end|>` tek token. Her içerik SentencePiece ile ayrı kodlanır; aralarda boşluk ya da satır sonu yok.
- Araç çağrısı: asistan içeriği `<|tool_call|>{"name": ..., "arguments": {...}}<|/tool_call|>`. Araç tanımları (OpenAI biçimi)
  sistem mesajına JSON satırları olarak yazılır. Araç sonucu `<|tool_result|> ... <|end|>`.
- Sistem mesajı olmayan sohbetlerin yarısına varsayılan sistem istemi eklenir (`--sistem-oran 0.5`, örnek kimliğine göre kararlı).
- İçerikte özel dizgelerden biri geçen örnek atılır (kullanıcı metni rol işaretine dönüşemesin).
- Üretim `<|end|>` görünce durur.

## Kayıp maskesi

Yalnız asistan içeriği ve onu kapatan `<|end|>` kayba girer. Sistem, kullanıcı, araç sonucu ve `<|assistant|>` işareti girmez.
Bir asistan turunda `weight: 0`, `loss_weight: 0` ya da `egit: false` varsa o tur da kayıp dışıdır. Çok turlu sohbette
varsayılan olarak tüm asistan turları öğrenilir (`--yalniz-son-asistan` ile yalnız sonuncusu).

`hazirla_sft.py` parquet'e `inputs` ve `targets` yazar; `targets`'ta kayıp dışı konumlar `maske` kimliğidir. MaxText'in
ShiftData'sı hedefi bir sola kaydırır ve `maske`ye eşit konumları kayıptan çıkarır. LoRA ve değerlendirme betikleri aynı kuralı
uygular. Paketleme (first_fit) örnek sınırlarını korur.

## Sözlük genişletme (`sozluk_genislet.py`)

10 sohbet tokenı (`<|system|> <|user|> <|assistant|> <|end|> <|tool_call|> <|/tool_call|> <|tool_result|> <|/tool_result|>
<|think|> <|/think|>`) sözlüğün sonuna eklenir ve sözlük 128'in katına yuvarlanır (kullanılmayan satırlar ayrılmış).
Yeni satırlar bir tanım sözcüğünün (ör. `<|user|>` için "Kullanıcı:") SentencePiece parçalarının gömme, çıkış ve bias
ortalamasıyla başlar; `<|end|>` ayraç (sep) satırını kopyalar, yani belge sonuyla aynı yerden başlar. Ayrılmış yedek satırların
bias'ı en küçük bias'ın 5 altındadır (üretilmesinler diye).
`ozel_tokenlar.json` kimlikleri, `maske` (pad varsa pad, yoksa unk) ve `end` kimliğini taşır.

## Akış

1. `scripts/mt2jif.py`: faz 1 MaxText kaydı -> HF (tohumun yapılandırmasıyla).
2. `sohbet/sozluk_genislet.py`: sohbet tokenlarını ekler -> `sohbet_hf`.
3. `scripts/hf2mt.py`: `sohbet_hf` -> MaxText başlangıç kaydı (yalnız TPU yolu).
4. `sohbet/hazirla_sft.py`: şablon + maske, 8 parça train parquet, val parquet, `meta.json`. sinav_tr'ye 8-gram sızıntı
   denetimi (`degerlendirme/sinav_tr/sizinti_denetimi.py`) tekrar yapılır, sızan örnek atılır.
5. Eğitim:
   - TPU: `maxtext_yama.py` ile yamalanmış MaxText `train_sft_native`. Muon (consistent RMS 0.2, wd 0.1), lr 2e-5, WSD
     (ısınma %3, son %30 düşüş, son oran 0.1), adım başına 64 x 2048 paketli dizi, 3 epoch. Bellek yetmezse
     per_device_batch 8 -> 4 -> 2 (gradyan biriktirme artar, global toplu aynı kalır).
   - T4: `lora_t4.py`. Taban fp16 ve donuk; LoRA r=64 alfa=128 (q,k,v,o,gate,up,down), yeni token satırları ve logit bias
     eğitilir. AdamW lr 2e-4 (yeni satırlar 1e-3), ısınma %3 + kosinüs, 2 epoch, ileri geçiş başına 8192 token x 4 birikim.
     Sonunda LoRA fp32'de tabana birleştirilir (`sft_hf`).
6. `sohbet/degerlendir.py`: faz 1 ve SFT modelini karşılaştırır.

Oturum süresi biterse (TPU 9 sa, T4 12 sa) defter kaydeder. Çıktıyı girdi olarak ekleyip defteri yeniden çalıştırınca devam eder.

## Değerlendirme (`degerlendir.py`)

- **sinav_tr taban:** sinav defteriyle aynı protokol (seçenek log-olasılığı, `acc` ve `acc_bayt`). `temiz.jsonl` girdi olarak
  eklenirse 358 temiz soru ayrıca raporlanır; yoksa 400 sorunun tamamı.
- **sinav_tr sohbet:** soru şablonla sorulur ("Yalnızca doğru seçeneğin harfini yaz."), A-D harf tokenlarının olasılığı
  karşılaştırılır. `bicim`: en olası token bir harf mi.
- **Fark:** modeller arası eşli bootstrap %95 aralığı.
- **val kaybı:** MaxText eval kaybıyla birebir aynı hesap (kaydırma + maske), dönüştürmenin doğruluğunu da sınar.
- **50 sohbet** (`sohbet_50.jsonl`): bilgi, yazma, yanlış öncül, uydurmama, matematik, araç çağrısı, biçim, dalkavukluk,
  kimlik, kod, çok turlu, güvenlik. Açgözlü üretim. `deger/sohbet_cikti.md` elle okunup her örneğe 0/1/2 puan verilir;
  her örnekte beklenen cevap notu var. `deger.json` `<|end|>` ile biten cevap ve geçerli JSON araç çağrısı sayılarını verir.

## CPU denemesi (`cpu_deneme/`)

Gerçek veri ve faz 1 kaydı bu ortamdan indirilemediği için `yerine_gecen.py` aynı şemada küçük veri (936 sohbet ve araç
örneği), 3000'lik SentencePiece ve 0,5M parametrelik rastgele Qwen3 tohumu üretir. `uctan_uca.sh` faz 1 yerine kısa bir
ön eğitim koşar, iki defteri CPU kipinde baştan sona çalıştırır.

Doğrulananlar (2026-12-16):
- MaxText eval'in saydığı asistan token sayısı (1165) parquet'teki maskeyle birebir aynı; gradyan biriktirmeli koşuda da.
- MaxText eval kaybı ile dönüştürülmüş HF modelinin torch val kaybı aynı (7.990 / 7.9896; 100 adımlık koşuda 4.273 / 4.2733).
- LoRA adım-0 val kaybı (8.0158) MaxText adım-0 eval kaybıyla (8.016) aynı; kesip devam ettirme kesintisiz koşuyla aynı
  sonucu veriyor; birleştirilmiş modelin val kaybı eğitimdeki val kaybıyla aynı.
- Değerlendirme, sohbet çıktısı ve Markdown dosyası üretiliyor.

Bu deneme hattın doğru bağlandığını gösterir; küçük model sohbet öğrenemez, kalite sayıları anlamsızdır.

## MaxText yaması (`maxtext_yama.py`, commit 4b5b24c)

1. `logits_dense` bias (faz 1 ile aynı).
2. `use_sft=true`, `tokenize_*=false`, sütunlar `['inputs','targets']` olduğunda MaxText'in sohbet şablonu ve
   SFTPromptMasking atlanır; hazır maskeli satırlar doğrudan paketlenir. Maske kimliği `JIFRAF_SFT_MASKE` ortam değişkeninden.
3. Değerlendirme yineleyicisi `global_batch_size_to_load_eval` kullanır. Özgün kod gradyan biriktirme dahil eğitim
   toplu boyutunu kullandığından biriktirme varken doğrulama kümesinin bir kısmını atlıyordu.

## Bilinen sınırlar

- Defterler gerçek Kaggle TPU ve T4 üzerinde henüz koşmadı; CPU kipinde baştan sona denendi.
- Hiperparametreler (lr, epoch) ilk tahmindir. İlk koşunun eval eğrisine ve 50 sohbete bakıp ayarlanmalı.
- `<|think|>` tokenları ayrıldı ama veride yok; şimdilik kullanılmıyor.
