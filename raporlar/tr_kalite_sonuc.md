# TR kalite süzgeci (C3) sonucu, 24 Ara 2026

Koşu: Kaggle `newaff/notebookc787341b6a` sürüm 1 (CPU, 48 dk, başarılı, oturum 387360131).
Kalıcı: Kaggle Dataset `newaff/jifraf-tr-kalite` (özel; modeller, puan parquet'leri, örneklem jsonl'leri, ozet.json).
Kod: GitHub dalı `tr-kalite` (taslak PR #7), `scripts/tr_kalite.py`.

## Üçüncü göz (Opus) planı nasıl değiştirdi
- Wiki-Tr-Plus etiketçisi belirsiz (Gemma olabilir) → Wiki modeli KARANTİNA, yalnız ölçüm.
- Ana sinyal Gemma'sız: fastText "FineWeb2-HQ'ya girdi mi" (150K HQ tur_Latn + / 148K ham FineWeb-2 tur_Latn −).
- Başarı ölçütü: kör insan denetimi (atılanların ≥%60'ı çöp olmalı) + atılan küme konu profili.

## Sayılar
| | HQ-mu modeli | Wiki modeli (karantina) |
|---|---|---|
| Tutulan test | AUC 0,870 | 3 kova doğruluk 0,79; Spearman(model, puan) 0,90 |
| Not | ham negatiflerin ~%10'u aslında HQ | puan uzunlukla yalnız 0,46 ilişkili → yalnız uzunluk değil |

Wiki-Tr-Plus: 633.630 belge, quality_score 0,37-4,43 (medyan 2,96), 390 farklı değer, 30+ konu (SCIENCE_TECHNOLOGY, HISTORY, ...).

Kaynak başına (kural süzgecinden geçen + alt %20 HQ-mu puanı atılırsa kalan token payı / HQ çıtası (HQ'nun %95'ini tutan eşik) üstü pay):
| Kaynak | örneklem | kural geçme | alt %20 at → kalan | HQ çıtası üstü |
|---|---|---|---|---|
| FineWeb2-HQ | 150K, ~111M tok | %98,7 | %85 | %97 |
| ham FineWeb-2 | 150K | %97 | %86 | %5 |
| Cosmos | 60K, ~96M tok | %79 | %82 | %32 |
| FinePDFs tur | 20K, ~157M tok | %76 | %59 | %16 |

## Kör denetim (Claude, 40 belge, etiketler `raporlar/tr_kalite/kor_etiket_claude.json`)
| Kaynak | atılan alt %20'de çöp | tutulanda çöp |
|---|---|---|
| Cosmos | 7/10 (%70) | 5/10 (%50) |
| FinePDFs | 3/11 (%27) | 1/9 (%11) |

## Yorum ve öneri
1. HQ-mu modeli FineWeb2-HQ'nun yargısını iyi taklit ediyor (AUC 0,87) ama Cosmos ve PDF'e taşınınca alan kayması var: HQ çıtası Cosmos'un %68'ini, PDF'in %84'ünü atardı. Bu çok sert; PDF'teki tez, rapor, mevzuat gibi değerli belgeleri de atıyor (kör denetimde PDF atılanların yalnız %27'si çöp, ölçüt %60 tutmadı).
2. **PDF: model süzgeci UYGULANMAZ**, yalnız kural süzgeci + kişisel veri maskesi (örneklemde TC kimlik no tabloları, özgeçmişler var; `mask_pii` şart).
3. **Cosmos: alt %20 atılabilir** (atılanların %70'i çöp) → 0,4B'den ~0,33B temiz token. Ama tutulanların da yarısı çöp: asıl kazanç ucuz kurallarda. Sesli Sözlük / "teriminin ... sözlükte anlamı" kalıpları, SEO anahtar kelime yığını ve haber başlık listeleri Cosmos'ta çok sık. Bu kalıplar için kural eklemek modelden daha çok çöp atar (tahmin, ölçülmedi).
4. **FineWeb2-HQ: dokunma** (en fazla alt %5, ~%3 token).
5. Wiki modeli Vikipedi içinde gerçekten kalite öğrenmiş (0,90), web'de HQ-mu ile ilişkisi düşük (0,07-0,45). BİLGE etiketçinin Gemma olmadığını yazılı doğrularsa, Wiki kolunun kendisini süzmek (zayıf taslak maddeleri atmak) ve "soğutma verisi" seçmek için kullanılabilir. Soru `bilge@tubitak.gov.tr` e-postasına eklenmeli (Sentetik setlerin üretici sorusuyla aynı e-posta).
6. Konu etiketi yan ürünü: Cosmos'ta atılan alt %20'nin %33'ü EDUCATION_ACADEMIA (çoğu sözlük sayfası bu konuya düşüyor), karışım raporunda kullanılabilir.

Temiz token kazancı (10B karışım TR kolu): FineWeb2-HQ 3,3B olduğu gibi; Cosmos 0,4 → ~0,33B; PDF 0,4 → kural sonrası ~0,3B. Net etki: çöp ~70M token azalır; yeni token kazancı yok, kazanç kalite.
