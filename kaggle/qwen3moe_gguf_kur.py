#!/usr/bin/env python3
"""qwen3moe_gguf.py (tek Kaggle hücresi) ve qwen3moe_gguf.ipynb'yi üretir: gerekli depo dosyaları base64 zip olarak
gövdenin (qwen3moe_gguf_govde.py) başına eklenir. Depo kökünden: python kaggle/qwen3moe_gguf_kur.py"""
import base64
import io
import json
import zipfile
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
DOSYALAR = ["scripts/jif2gguf.py", "scripts/q3moe_bpb.py", "llama_cpp/jif_nll.cpp",
            "llama_cpp/llama-cpp-jifraf-w3h128.patch"]

b = io.BytesIO()
with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
    for f in DOSYALAR:
        z.writestr(f, (KOK / f).read_bytes())
govde = (KOK / "kaggle/qwen3moe_gguf_govde.py").read_text()
kod = f"CODE_B64 = '{base64.b64encode(b.getvalue()).decode()}'\n\n" + govde
(KOK / "kaggle/qwen3moe_gguf.py").write_text(kod)
md = ("# Budanmış Qwen3-30B-A3B (REAP 48 uzman) -> Q3_H128 GGUF (Kaggle CPU, Internet On)\n\n"
      "Girdi: REAP sonuç veri seti (reap_puanlari.json, ozet.json, belge_nll_48.npz) ve REAP'in değerlendirme "
      "dosyası. Çıktı: GGUF, qwen3moe_sonuc.json (boyut, sözlük denetimi, örnek üretim, llama-bench, TR bpb).")
nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": [md]},
                {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [kod]}],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
(KOK / "kaggle/qwen3moe_gguf.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print("yazıldı:", len(kod), "karakter")
