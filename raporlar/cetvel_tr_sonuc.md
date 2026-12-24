# Türkçe ölçüm cetveli sonuçları — 24 Ara 2026

Kaggle CPU, fp32, 0 atış (GSM8K 3 atış). Plan: cetvel_tr_plan.md. Defterler kaggle.com/code/newaff/jifraf-cetvel-{qwen,g0,faz1}.
qwen = Qwen3-0.6B-Base, g0 = sözlük nakli + LoRA tohumu (eğitim öncesi), faz1 = JIFRAF-2B yoğun faz 1 (11443).

| Set (ana ölçü) | n | qwen | g0 | faz1 | faz1−qwen |
|---|---|---|---|---|---|
| Belebele-tr (acc_bayt) | 900 | 0,368 | 0,318 | 0,357 | −0,011 |
| XCOPA-tr (acc) | 500 | 0,558 | 0,560 | **0,616** | +0,058 |
| ARC-Challenge-TR (acc_bayt) | 1172 | 0,273 | 0,274 | **0,323** | +0,050 |
| TurBLiMP (acc, iyi>kötü) | 1600 | 0,751 | 0,808 | **0,933** | +0,182 |
| Sınav 400 (acc_bayt) | 400 | 0,475 | 0,450 | **0,543** | +0,068 |
| TurkishMMLU (acc_bayt; 5 şık, şans 0,20) | 900 | 0,230 | 0,239 | 0,236 | +0,006 |
| TurkishMMLU harf puanı | 900 | 0,312 | 0,277 | 0,254 | −0,058 |
| HellaSwag-TR (acc_bayt) | 1000 | 0,362 | 0,396 | **0,623** | +0,261 |
| PIQA-TR (acc) | 1000 | 0,543 | 0,584 | **0,649** | +0,106 |
| GSM8K-TR (tam eşleşme) | 200 | 0,135 | — | 0,110 | −0,025 |

Kaba standart hata: n=1000'de ±0,015, n=500'de ±0,022 → Belebele ve MMLU farkları gürültü düzeyinde, diğer artışlar açık.

**Okuma:**
- Faz 1 eğitimi Türkçe dil bilgisini ve gündelik akıl yürütmeyi belirgin artırdı: TurBLiMP 0,75→0,93 (BİLGE-9B ~%95), HellaSwag-TR +0,26, PIQA-TR +0,11, ARC-TR +0,05.
- Bilgi ağırlıklı TurkishMMLU 0,6B'de şans düzeyinde (üç model de). Harf puanında Qwen önde: talimat/biçim alışkanlığı, bilgi değil.
- Belebele (uzun pasaj okuma) değişmedi. GSM8K-TR 0,135→0,110 (n=200, ±0,023): matematikte hafif unutma olabilir, gürültü sınırında.
- **Eşitlik:** fp32'de eşitlik oranı tüm setlerde ≤%1 (en çok MMLU %1). BİLGE'nin %48'i bf16 kaynaklı; bizde sorun yok.
- BİLGE ile mutlak kıyas yapılmaz (şablon/atış farklı); qwen satırı çapa.
