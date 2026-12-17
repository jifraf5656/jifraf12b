"""kaggle/onarim_uzun_tpu.ipynb üretir: 1B tokenlik uzun onarım koşusu (Kaggle TPU v5e-8, oturumlar arası devam).

Gömülü (zip+base64): scripts/onarim/*.py, ölçüm seti tr_alt14.jsonl, sinav_tr soruları. Koşucu kaggle/onarim_uzun_tpu.py.
tr_alt14.jsonl verilmezse onarim_qwen3_tpu.ipynb'nin gömülü kopyasından alınır (aynı 249 belge).

  python kaggle/onarim_uzun_gen_nb.py
  python kaggle/onarim_uzun_gen_nb.py --eval tr_alt14.jsonl --out kaggle/onarim_uzun_tpu.ipynb
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SINAV = REPO / "degerlendirme" / "sinav_tr" / "tum_sorular.jsonl"


def eski_eval() -> bytes:
    nb = json.loads((REPO / "kaggle" / "onarim_qwen3_tpu.ipynb").read_text(encoding="utf-8"))
    for h in nb["cells"]:
        kaynak = "".join(h["source"]) if isinstance(h["source"], list) else h["source"]
        if kaynak.startswith("CODE_B64 = "):
            z = zipfile.ZipFile(io.BytesIO(base64.b64decode(eval(kaynak[len("CODE_B64 = "):].strip()))))  # noqa: S307
            return z.read("tr_alt14.jsonl")
    raise SystemExit("onarim_qwen3_tpu.ipynb içinde gömülü tr_alt14.jsonl bulunamadı; --eval ver")


def kod_zip(eval_bayt: bytes) -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in sorted((REPO / "scripts" / "onarim").glob("*.py")):
            z.write(p, f"scripts/onarim/{p.name}")
        z.writestr("tr_alt14.jsonl", eval_bayt)
        z.write(SINAV, "degerlendirme/sinav_tr/tum_sorular.jsonl")
    return base64.b64encode(buf.getvalue()).decode()


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default=None, help="reap_qwen3_kaggle.ipynb'deki ölçüm seti (249 belge)")
    ap.add_argument("--out", default=str(REPO / "kaggle" / "onarim_uzun_tpu.ipynb"))
    a = ap.parse_args()
    kod = kod_zip(Path(a.eval).read_bytes() if a.eval else eski_eval())
    kosucu = (REPO / "kaggle" / "onarim_uzun_tpu.py").read_text(encoding="utf-8")
    nb = {"cells": [
        md("# Budanmış Qwen3-30B-A3B-Base (REAP, 48 uzman): 1B tokenlik onarım\n\n"
           "Kaggle TPU v5e-8, Internet On. Girdi: `newaff/jifraf-reap-qwen3-sonuc` (reap_puanlari.json).\n\n"
           "Sırlar (Add-ons > Secrets): `HF_TOKEN` + `JIFRAF_HF_DEPO` (varsayılan hedef, özel HF deposu) ya da "
           "`JIFRAF_KAYIT_HEDEF=kaggle` + `KAGGLE_USERNAME` + `KAGGLE_KEY` + `JIFRAF_KAGGLE_VERI`. Kodda anahtar yok.\n\n"
           "Her oturum son kayıttan devam eder ve süre dolmadan kendi durur; aynı defteri yeniden çalıştırmak yeter. "
           "Her ~50M tokende TR bpb ve sinav_tr; özet `/kaggle/working/onarim_uzun/ozet.md`. Ayrıntı: raporlar/onarim_uzun.md."),
        code("CODE_B64 = " + repr(kod) + "\n"),
        code(kosucu),
    ], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    Path(a.out).write_text(json.dumps(nb, ensure_ascii=False), encoding="utf-8")
    print(a.out, len(kod) // 1024, "KB gömülü kod")


if __name__ == "__main__":
    main()
