"""kaggle/onarim_qwen3_tpu.ipynb üretir: scripts/onarim/*.py + ölçüm seti (tr_alt14.jsonl) zip+base64 gömülü,
koşucu kaggle/onarim_qwen3_tpu.py. Kaggle'da: Accelerator TPU v5e-8, Internet On,
Add Input -> newaff/jifraf-reap-qwen3-sonuc.

  python kaggle/onarim_gen_nb.py --eval tr_alt14.jsonl
"""
import argparse
import base64
import io
import json
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--eval", required=True, help="reap_qwen3_kaggle.ipynb'deki ölçüm seti (249 belge)")
ap.add_argument("--out", default=str(REPO / "kaggle" / "onarim_qwen3_tpu.ipynb"))
a = ap.parse_args()

buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for p in sorted((REPO / "scripts" / "onarim").glob("*.py")):
        z.write(p, f"scripts/onarim/{p.name}")
    z.write(a.eval, "tr_alt14.jsonl")
kod = base64.b64encode(buf.getvalue()).decode()
kosucu = (REPO / "kaggle" / "onarim_qwen3_tpu.py").read_text(encoding="utf-8")


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}


nb = {"cells": [
    md("# Budanmış Qwen3-30B-A3B-Base (REAP, 48 uzman) onarım ölçümü\n\n"
       "Kaggle TPU v5e-8, Internet On. Girdi: `newaff/jifraf-reap-qwen3-sonuc` (reap_puanlari.json).\n\n"
       "A: tüm parametreler, B: yalnız yönlendirici + uzmanlar. Her ~2,5M tokende TR bpb; sonuç `/kaggle/working/onarim/ozet.md`.\n"
       "Ayarlar ortam değişkenleriyle: JIFRAF_TOK_M (50), JIFRAF_LR (2e-5), JIFRAF_PDB (4), JIFRAF_KOSULAR (A,B)."),
    code("CODE_B64 = " + repr(kod) + "\n"),
    code(kosucu),
], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
Path(a.out).write_text(json.dumps(nb, ensure_ascii=False), encoding="utf-8")
print(a.out, len(kod) // 1024, "KB gömülü kod")
