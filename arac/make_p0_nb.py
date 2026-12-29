"""kaggle/jifraf2b_hesap_p0.ipynb üretir: hesap aracı yoklaması (eğitimsiz), JIFRAF-2B SFT adayları + ham Qwen3-0.6B.
Girdi: newaff/jifraf2b-sft-v3-cikti (sft_hf, sft_hf_e1); isteğe bağlı v2 çıktısı. İnternet açık (Qwen indirmesi). T4 önerilir.
Kullanım: python arac/make_p0_nb.py"""
import base64, io, json, os, sys, zipfile
# argüman: çıktı_adı qwen ek_argümanlar (ör. jifraf2b_hesap_test '' '--karsi --dogrula')
CIKIS_AD = sys.argv[1] if len(sys.argv) > 1 else 'jifraf2b_hesap_p0'
QWEN = sys.argv[2] if len(sys.argv) > 2 else 'Qwen/Qwen3-0.6B'
EK = sys.argv[3] if len(sys.argv) > 3 else ''
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOSYA = ['hesap_araci.py', 'sablon.py', 'degerlendir.py', 'matematik.jsonl']
t = io.BytesIO()
with zipfile.ZipFile(t, 'w', zipfile.ZIP_DEFLATED) as z:
    for d in DOSYA:
        z.write(os.path.join(KOK, 'arac', d), d)
B64 = base64.b64encode(t.getvalue()).decode()
KOD = r'''import os, sys, glob, json, subprocess, base64, io, zipfile, shutil
CODE_B64 = '%(b64)s'
A = '/kaggle/working/arac'; os.makedirs(A, exist_ok=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE_B64))).extractall(A)
import transformers
from packaging.version import Version
if Version(transformers.__version__) < Version('4.51'):
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'transformers>=4.51'], check=False)
modeller = []
for st in sorted(glob.glob('/kaggle/input/**/model.safetensors', recursive=True)):
    d = os.path.dirname(st)
    if os.path.exists(os.path.join(d, 'tok_64k.model')) and os.path.exists(os.path.join(d, 'ozel_tokenlar.json')):
        parca = d.split('/')
        ad = ('v4_' if 'v4' in d else 'v3_' if 'v3' in d else 'v2_' if 'lora2' in d or 'v2' in d else '') + parca[-1]
        modeller += ['--jifraf', f'{ad}={d}']
print('modeller:', modeller, flush=True)
QWEN = os.environ.get('JIFRAF_QWEN', '%(qwen)s')
EK = '%(ek)s'.split()
setler = [('mat', os.path.join(A, 'matematik.jsonl'))] + [('ayrik', y) for y in sorted(glob.glob('/kaggle/input/**/hesap_arac_ayrik.jsonl', recursive=True))[:1]]
for sad, sor in setler:
    kom = [sys.executable, '-u', os.path.join(A, 'hesap_araci.py'), '--sorular', sor, '--out', f'/kaggle/working/hesap_{sad}',
           *modeller, *(['--qwen', f'qwen06={QWEN}'] if QWEN else []), *EK]
    p = subprocess.Popen(kom, cwd=A, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for satir in p.stdout:
        print(satir, end='', flush=True)
    p.wait(); print(sad, 'çıkış kodu', p.returncode)
''' % {'b64': B64, 'qwen': QWEN, 'ek': EK}
nb = {'cells': [
    {'cell_type': 'markdown', 'metadata': {}, 'source': ['# JIFRAF-2B hesap aracı yoklaması (P0, eğitimsiz)\n\n',
        'sinav_tr matematik 100 soru: doğrudan harf vs hesap aracı (ifade yaz → biz hesaplarız → harf). '
        'Modeller: /kaggle/input altındaki SFT çıktıları + ham Qwen3-0.6B. Girdi: jifraf2b-sft-v3-cikti. GPU T4, İnternet açık.\n']},
    {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': KOD.splitlines(keepends=True)}],
    'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                 'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 4}
c = os.path.join(KOK, 'kaggle', CIKIS_AD + '.ipynb')
json.dump(nb, open(c, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('yazıldı', c, os.path.getsize(c))
