import json, base64, gzip
src='/mnt/project-files/jifraf12b/faz1mini/val_bagimsiz/ham/tr.jsonl'
L=[l for l in open(src,encoding='utf-8') if l.strip()]
alt=[L[i] for i in range(7,len(L),14)]
txt=''.join(alt); ch=sum(len(json.loads(l)['text']) for l in alt)
import collections; print(len(alt), ch, collections.Counter(json.loads(l)['kaynak'] for l in alt))
open('tr_alt14.jsonl','w',encoding='utf-8').write(txt)
b64=lambda b: base64.b64encode(gzip.compress(b,9)).decode()
reap=b64(open('/home/user/reap/reap_qwen3.py','rb').read()); veri=b64(txt.encode())
def code(s): return {"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s}
c1='''# REAP: Qwen3-30B-A3B-Base Türkçe budama ölçümü (GPU T4, Internet On). Eğitim yok.
import os, sys, subprocess, base64, gzip, json
os.environ["HF_XET_CHUNK_CACHE_SIZE_BYTES"]="0"
subprocess.run([sys.executable,"-m","pip","install","-q","-U","transformers","safetensors","huggingface_hub","datasets"],check=True)
W="/kaggle/working/reap"; os.makedirs(W,exist_ok=True)
open("/kaggle/working/reap_qwen3.py","wb").write(gzip.decompress(base64.b64decode(__REAP__)))
open("/kaggle/working/tr_alt14.jsonl","wb").write(gzip.decompress(base64.b64decode(__VERI__)))
print(subprocess.run(["nvidia-smi"],capture_output=True,text=True).stdout); print(subprocess.run(["free","-g"],capture_output=True,text=True).stdout); print(subprocess.run(["df","-h","/tmp","/kaggle/working"],capture_output=True,text=True).stdout)
'''.replace("__REAP__",repr(reap)).replace("__VERI__",repr(veri))
c2='''env=dict(os.environ, HF_XET_CHUNK_CACHE_SIZE_BYTES="0", PYTHONUNBUFFERED="1")
cmd=[sys.executable,"-u","/kaggle/working/reap_qwen3.py","--model","Qwen/Qwen3-30B-A3B-Base","--eval","/kaggle/working/tr_alt14.jsonl",
     "--out",W,"--indirme-dizini","/tmp/qwen3_moe","--sil-parca","--uzman","64,48,24"]
p=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=env)
with open(W+"/log.txt","w") as lf:
    for line in p.stdout:
        print(line,end="",flush=True); lf.write(line); lf.flush()
print("cikis kodu",p.wait())
'''
c3='''import numpy as np, glob
oz=json.load(open(W+"/ozet.json")); E=128
t=np.load(f"{W}/belge_nll_{E}.npz"); n0,b=t["nll"],t["bayt"]; rng=np.random.default_rng(0)
satir=["| Uzman | TR bpb | Fark | %95 aralik (belge bootstrap) |","|---|---|---|---|"]
for K in [128,64,48,24]:
    n=np.load(f"{W}/belge_nll_{K}.npz")["nll"]; d=(n-n0)/np.log(2)
    bs=[d[i].sum()/b[i].sum() for i in (rng.integers(0,len(b),len(b)) for _ in range(2000))]
    satir.append(f"| {K} | {oz['sonuc'][str(K)]['bpb']:.4f} | {d.sum()/b.sum():+.4f} | [{np.percentile(bs,2.5):+.4f}; {np.percentile(bs,97.5):+.4f}] |")
s="\\n".join(satir); print(s); open(W+"/tablo_aralik.md","w").write(s+"\\n")
print(json.dumps(oz,indent=1,ensure_ascii=False))
'''
nb={"cells":[code(c1),code(c2),code(c3)],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"},"language_info":{"name":"python"},"kaggle":{"accelerator":"nvidiaTeslaT4","isInternetEnabled":True}},"nbformat":4,"nbformat_minor":4}
json.dump(nb,open('reap_qwen3_kaggle.ipynb','w'),ensure_ascii=False)
