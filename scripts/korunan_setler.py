"""Sızıntı filtresinin koruduğu metinleri toplar ve filtreyi kurar.

python scripts/korunan_setler.py --val faz1mini/val_bagimsiz/ham --out sizinti/filtre.npz [--hf-yok]

Korunan setler:
  val_tr / val_en / val_tr_kisa : bağımsız doğrulama seti (val_bagimsiz.py kur çıktısı); cümle düzeyinde öğe
  HF testleri (aşağıdaki TESTLER): her satırın tüm metin alanları (soru + şıklar + bağlam) TEK öğe
Yüklenemeyen HF testi atlanır ama manifest'e "yuklenemedi" diye yazılır; 10B koşusu `zorunlu` listesiyle
eksik filtreyi reddeder. HF kimlikleri/config'leri bu dosyada; ilk Kaggle koşusunda doğrulanır.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from jifraf12b.data.sizinti import SizintiFiltresi   # noqa: E402

_SENT = re.compile(r"(?<=[.!?…])\s+")
VAL_SETLER = ("tr", "en", "tr_kisa")

# (ad, hf yolu, config listesi | None = tüm config'ler | "" = config yok, bölümler)
TESTLER = [
    ("turkishmmlu", "AYueksel/TurkishMMLU", None, ("test", "dev", "validation")),
    ("belebele_tr", "facebook/belebele", ["tur_Latn"], ("test",)),
    ("belebele_en", "facebook/belebele", ["eng_Latn"], ("test",)),
    ("xcopa_tr", "cambridgeltl/xcopa", ["tr"], ("test", "validation")),
    ("xnli_tr", "facebook/xnli", ["tr"], ("test", "validation")),
    ("gsm8k", "openai/gsm8k", ["main"], ("test",)),
    ("math", "EleutherAI/hendrycks_math", None, ("test",)),
    ("math500", "HuggingFaceH4/MATH-500", [""], ("test",)),
    ("humaneval", "openai/openai_humaneval", [""], ("test",)),
    ("mbpp", "google-research-datasets/mbpp", ["full"], ("test", "validation", "prompt")),
    ("mmlu", "cais/mmlu", ["all"], ("test", "validation", "dev")),
    ("hellaswag", "Rowan/hellaswag", [""], ("validation", "test")),
    ("arc", "allenai/ai2_arc", ["ARC-Challenge", "ARC-Easy"], ("test", "validation")),
]
_ATLA_ALAN = re.compile(r"(^|_)(id|idx|label|answer_?idx|url|link|subject|split|source|lang|level|type|"
                        r"task_id|test_setup_code|ctx_[ab]|activity_label|source_id|correct_answer_num)$", re.I)
AZAMI_SATIR = 60_000
# BİLGE cetveli (scripts/cetvel_tr.py yükleyicileri, tam set, örneklemsiz): load_dataset şemaları düzensiz, dosyadan okunur.
# TurkishMMLU / Belebele / XCOPA yukarıdaki TESTLER'de. FLORES (Belebele kaynağı) HF'de kapılı: HF_TOKEN ile ileride.
DOSYA_TESTLER = ("arc_tr", "hellaswag_tr", "piqa_tr", "gsm8k_tr", "turblimp")


def _metinler(v) -> list[str]:
    if isinstance(v, str):
        return [v]
    if isinstance(v, (list, tuple)):
        return [x for e in v for x in _metinler(e)]
    if isinstance(v, dict):
        return [x for e in v.values() for x in _metinler(e)]
    return []


def satir_metni(row: dict) -> str:
    """Bir test satırının tüm metin alanları tek metin (şema bağımsız)."""
    parca = []
    for k, v in row.items():
        if _ATLA_ALAN.search(k):
            continue
        parca += [s for s in _metinler(v) if s and s.strip()]
    return "\n".join(parca)


def val_ogeleri(val: Path) -> dict[str, list[str]]:
    out = {}
    for ad in VAL_SETLER:
        p = val / f"{ad}.jsonl"
        if not p.exists():
            continue
        og = []
        for line in p.open(encoding="utf-8"):
            if line.strip():
                t = json.loads(line)["text"]
                og += [s for s in (_SENT.split(t) if ad != "tr_kisa" else [t]) if s.strip()]
        out[f"val_{ad}"] = og
    return out


def hf_ogeleri(token: str | None = None) -> tuple[dict[str, list[str]], dict]:
    from datasets import get_dataset_config_names, load_dataset
    out, durum = {}, {}
    for ad, yol, configs, bolumler in TESTLER:
        og, ayrinti = [], []
        try:
            cl = configs if configs is not None else get_dataset_config_names(yol, token=token)
        except Exception as e:                                   # noqa: BLE001
            durum[ad] = {"yuklenemedi": f"config listesi: {e!r}"[:300]}
            continue
        for c in cl:
            for b in bolumler:
                try:
                    ds = load_dataset(yol, c or None, split=b, token=token)
                except Exception as e:                           # noqa: BLE001  (bölüm yoksa normal)
                    ayrinti.append(f"{c}/{b}: {type(e).__name__}")
                    continue
                for i, row in enumerate(ds):
                    if len(og) >= AZAMI_SATIR:
                        break
                    t = satir_metni(row)
                    if t:
                        og.append(t)
        if og:
            out[ad] = og
            durum[ad] = {"oge": len(og), "atlanan_bolum": ayrinti[:20]}
        else:
            durum[ad] = {"yuklenemedi": "; ".join(ayrinti[:10]) or "satır yok"}
        print(f"[korunan] {ad}: {durum[ad]}", flush=True)
    return out, durum


def dosya_ogeleri() -> tuple[dict[str, list[str]], dict]:
    import cetvel_tr as ct
    yuk = {"arc_tr": lambda: ct.ogeler_arc(), "hellaswag_tr": lambda: ct.ogeler_hellaswag(None),
           "piqa_tr": lambda: ct.ogeler_piqa(None), "turblimp": lambda: ct.ogeler_turblimp(None),
           "gsm8k_tr": lambda: [{"bag": o["istem"].rsplit("Soru: ", 1)[-1], "sec": [o["cevap"] or ""]}
                                for o in ct.ogeler_gsm8k(None)]}
    out, durum = {}, {}
    for ad in DOSYA_TESTLER:
        try:
            og = [(o["bag"] + "\n" + "\n".join(s.strip() for s in o["sec"])).strip() for o in yuk[ad]()]
            out[ad] = og
            durum[ad] = {"oge": len(og)}
        except Exception as e:                                   # noqa: BLE001
            durum[ad] = {"yuklenemedi": repr(e)[:300]}
        print(f"[korunan] {ad}: {durum[ad]}", flush=True)
    return out, durum


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hf-yok", action="store_true", help="HF testlerini atla (CPU denemesi)")
    ap.add_argument("--kapsama", type=float, default=0.5)
    a = ap.parse_args()
    import os
    setler = val_ogeleri(a.val)
    assert setler, f"{a.val} içinde val seti yok (önce val_bagimsiz.py kur)"
    durum = {}
    if not a.hf_yok:
        hf, durum = hf_ogeleri(os.environ.get("HF_TOKEN"))
        setler.update(hf)
        dy, dd = dosya_ogeleri()
        setler.update(dy); durum.update(dd)
    f = SizintiFiltresi.kur(setler, kapsama_esik=a.kapsama)
    f.manifest["hf_durum"] = durum
    f.kaydet(a.out)
    print(json.dumps({k: v for k, v in f.manifest.items() if k != "hf_durum"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
