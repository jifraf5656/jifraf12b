# Türkçe ölçüm cetveli (BİLGE setleri) — 24 Ara 2026

**Amaç:** 2B/12B'yi TÜBİTAK BİLGE raporundaki set ailesiyle aynı cetvelde ölçmek (raporlar/bilge_inceleme.md "Alalım" 1-2).

**Setler ve ana ölçü (önceden sabit):** Belebele-tr 900 (acc_bayt) · XCOPA-tr 500 (acc) · ARC-Challenge-TR 1172 (acc_bayt) ·
TurBLiMP 16 olgu × 100 çift (toplam logp iyi>kötü, cümle [sep]'ten) · sınav 400 (acc_bayt) · TurkishMMLU 9×100 test
(acc_bayt; ek: harfli istemde " A..E" puanı) · HellaSwag-TR 1000/1554 (acc_bayt) · PIQA-TR val 1000/1838 (acc) ·
GSM8K-TR 200/1319 (3 atış açgözlü, "\n\n"/"Soru:" durdurma, sayı tam eşleşme; g0'da ölçülmez).
Alt örnekler tohum 0, her modelde aynı kimlikler → eşli bootstrap (cetvel_ozet.json "fark").

**Puanlama:** eq1a.secenek_puan, model ve logitler fp32. Eşitlik: en iyiye 1e-4'ten yakın seçenekler eşit; doğru aralarındaysa
1/k puan (argmax'ın A'ya kaymasını önler); eşitlik oranı (es, es_bayt) raporlanır. **bf16 sorunu bizde yok:** sinav_tr/eq1a zaten
fp32 (tohum_yukle .float(), final_logits .float()); BİLGE'nin %48 eşitliği bf16 kaynaklı.

**Sızıntı filtresi:** korunan_setler.py DOSYA_TESTLER: arc_tr, hellaswag_tr, piqa_tr, gsm8k_tr, turblimp (tam set).
TurkishMMLU/Belebele/XCOPA zaten vardı. FLORES (Belebele kaynağı) HF'de kapılı, HF_TOKEN ile sonra.

**Koşu:** Kaggle CPU, model başına ayrı defter (faz1 / g0 / qwen) paralel; 10,5 sa sonra yeni sete başlamaz, çıktı girdi
olarak eklenip yeniden koşunca kaldığı setten devam.

**BİLGE ile kıyas:** şablon/atış/ölçü aynı değilse mutlak sayılar kıyaslanmaz; bizim qwen satırı çapa.

Üçüncü göz (Opus 5.5) önerileri plana katıldı: 1e-4 eşik + 1/k, TurBLiMP [sep], MMLU harf puanı ek, GSM8K g0'da yok +
durdurma dizisi, ana ölçüler önceden sabit, paralel defterler.
