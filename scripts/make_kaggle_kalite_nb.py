"""tr_kalite.py + jdata modüllerini gömülü tek Kaggle defteri üretir (CPU, Internet açık)."""
import json, sys
from pathlib import Path
K = Path(__file__).resolve().parent.parent
def kod(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
def yaz(ad, yol): return kod(f"%%writefile {ad}\n" + Path(yol).read_text(encoding="utf-8"))
h = [{"cell_type": "markdown", "metadata": {}, "source": "# JIFRAF TR kalite süzgeci (C3)\nAna sinyal: FineWeb2-HQ'ya girdi mi (fastText). Wiki-Tr-Plus: karantinada ikinci sinyal. Çıktı: /kaggle/working/tr_kalite"},
     kod("import subprocess,sys\nfor p in ('fasttext','fasttext-wheel'):\n    if subprocess.run([sys.executable,'-m','pip','install','-q',p]).returncode==0:\n        break\nsubprocess.run([sys.executable,'-m','pip','install','-q','-U','datasets','huggingface_hub','pyarrow'])\nimport os; os.makedirs('/kaggle/working/kod/jdata',exist_ok=True); os.chdir('/kaggle/working/kod')\nopen('jdata/__init__.py','w').close()")]
for m in ("normalize", "quality", "quality_score"):
    h.append(yaz(f"jdata/{m}.py", K / "jifraf12b" / "data" / f"{m}.py"))
h.append(yaz("tr_kalite.py", K / "scripts" / "tr_kalite.py"))
h.append(kod("import subprocess,sys\np=subprocess.Popen([sys.executable,'-u','tr_kalite.py','--cikti','/kaggle/working/tr_kalite'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)\nfor l in p.stdout: print(l,end='')\nassert p.wait()==0"))
h.append(kod("import json;print(json.dumps(json.load(open('/kaggle/working/tr_kalite/ozet.json'))['olcum'],ensure_ascii=False,indent=1)[:6000])"))
nb = {"cells": h, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 4}
out = Path(sys.argv[1]) if len(sys.argv) > 1 else K / "kaggle" / "tr_kalite_kaggle.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8"); print(out)
