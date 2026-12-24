"""BİLGE setleriyle Türkçe ölçüm cetveli defterleri (Kaggle CPU, Internet On), model başına bir defter (paralel koşu):
  kaggle/jifraf_cetvel_faz1.ipynb  girdi: jifraf2b-faz1-kayit + jifraf2b-hazirlik çıktısı (tok_64k.model)
  kaggle/jifraf_cetvel_g0.ipynb    girdi: fork-of-notebookee3280977c çıktısı (isin_v5ben3_gomme.pt) + jifraf2b-hazirlik
  kaggle/jifraf_cetvel_qwen.ipynb  girdi yok (Qwen3-0.6B-Base HF'den)
Kesilirse: aynı defteri, kendi önceki çıktısı girdi olarak eklenmiş halde yeniden Save & Run All; biten setler atlanır.
Birleştirme: üç çıktı tek defterde girdi -> python scripts/cetvel_tr.py --birlestir DIR.
python scripts/make_kaggle_cetvel_nb.py   [CPU provası: JIFRAF_KOK=<dizin> JIFRAF_GIRDI=<dizin> JIFRAF_CPU_DENEME=1]
"""
from __future__ import annotations

import base64
import io
import json
import zipfile

import make_kaggle_tpu2b_nb as t

FILES = sorted(set(t.FILES) | {"scripts/cetvel_tr.py", "scripts/korunan_setler.py"})

KOS = r"""
MODEL = '@@MODEL@@'
kos([sys.executable, '-m', 'pip', 'install', '-q', 'sentencepiece', 'huggingface_hub', 'transformers', 'datasets', 'pyarrow']
    + (['orbax-checkpoint', 'jax[cpu]', 'etils'] if MODEL == 'faz1' else []))
from huggingface_hub import snapshot_download
QWEN = snapshot_download('Qwen/Qwen3-0.6B-Base', local_dir='/tmp/qwen3_06b_base')
OUT = os.path.join(KOK, 'cetvel'); os.makedirs(OUT, exist_ok=True)
for f in bul('*__*.json'):                      # önceki sürüm çıktısı girdi olarak eklendiyse: biten setler atlanır
    if not os.path.exists(os.path.join(OUT, os.path.basename(f))):
        shutil.copy(f, OUT)
S = lambda f: os.path.join(KOD, 'scripts', f)
J = {**os.environ, 'JAX_PLATFORMS': 'cpu', 'JIFRAF_CETVEL_BITIS': str(T0 + 10.5 * 3600)}
arg = ['--ad', MODEL, '--qwen', QWEN, '--out', OUT, '--sinav', os.path.join(KOD, 'degerlendirme', 'sinav_tr')]
if MODEL == 'qwen':
    arg += ['--qwen-taban']
else:
    arg += ['--tok', bul('tok_64k.model')[0]]
    if MODEL == 'g0':
        arg += ['--pt', bul('isin_v5ben3_gomme.pt')[0], '--setler', 'belebele,xcopa,arc,turblimp,sinav,mmlu,hellaswag,piqa']
    else:
        PT = '/tmp/faz1_son.pt'
        if not os.path.exists(PT):
            hep = sorted({r for r, ds, fs in os.walk(GIRDI, followlinks=True) if os.path.basename(r) == 'checkpoints' and any(d.isdigit() for d in ds)})
            F1 = [c for c in hep if os.path.basename(os.path.dirname(c)) == 'faz1'] or hep
            print('faz1 kayıt:', F1, flush=True)
            rc, _ = kos([sys.executable, '-u', S('mt2jif.py'), F1[-1], PT, 'son'], env=J)
            assert rc == 0, 'mt2jif'
        arg += ['--pt', PT]
if CPU_DENEME:
    arg += ['--azami', '5', '--gsm-n', '2']
rc, _ = kos([sys.executable, '-u', S('cetvel_tr.py'), *arg], env=J)
kos([sys.executable, '-u', S('cetvel_tr.py'), '--birlestir', OUT])
print('cetvel rc', rc, '|', round((time.time() - T0) / 60), 'dk', flush=True)
"""


def _b64() -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in FILES:
            z.write(t.REPO / f, f)
    return base64.b64encode(buf.getvalue()).decode()


if __name__ == "__main__":
    ortak = t.cell(t.ORTAK.replace("@@B64@@", _b64()))
    for m, girdi in (("faz1", "jifraf2b-faz1-kayit + jifraf2b-hazirlik çıktısı"),
                     ("g0", "fork-of-notebookee3280977c çıktısı (isin_v5ben3_gomme.pt) + jifraf2b-hazirlik çıktısı"),
                     ("qwen", "yok")):
        n = t.nb([t.cell(f"# JIFRAF Türkçe ölçüm cetveli: {m} (Kaggle CPU, Internet On)\n\nBelebele, XCOPA, ARC-TR, TurBLiMP, sınav 400, "
                         f"TurkishMMLU, HellaSwag-TR, PIQA-TR, GSM8K-TR. Girdi: {girdi}. Plan: raporlar/cetvel_tr_plan.md", "markdown"),
                  ortak, t.cell(KOS.replace("@@MODEL@@", m))])
        s = json.dumps(n, ensure_ascii=False, indent=1)
        assert len(s.encode()) < t.SINIR, f"{m} {len(s.encode())} bayt"
        out = t.REPO / "kaggle" / f"jifraf_cetvel_{m}.ipynb"
        out.write_text(s, encoding="utf-8")
        print(out, len(s.encode()), "bayt")
