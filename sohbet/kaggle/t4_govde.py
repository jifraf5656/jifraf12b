import os, sys, subprocess, json, time, glob, shutil, base64, io, zipfile
T0 = time.time()
KOK = os.environ.get('JIFRAF_KOK', '/kaggle/working')
GIRDI = os.environ.get('JIFRAF_GIRDI', '/kaggle/input')
CPU_DENEME = os.environ.get('JIFRAF_CPU_DENEME') == '1'
GECICI = os.environ.get('JIFRAF_GECICI', '/tmp' if not CPU_DENEME else os.path.join(KOK, 'gecici'))
KOD = os.path.join(GECICI, 'jifraf_kod')
CIKTI = os.path.join(KOK, 'sft_lora_cikti')
os.makedirs(CIKTI, exist_ok=True); os.makedirs(GECICI, exist_ok=True)

def kos(cmd, env=None, cwd=None):
    p = subprocess.Popen(cmd, env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    son = []
    for line in p.stdout:
        son = (son + [line])[-40:]
        if not (line.startswith(('W1', 'I1', 'WARNING:root', 'I0000', 'W0000')) or 'Loading weights' in line or 'Warning' in line):
            print(line, end='', flush=True)
    return p.wait(), son

def bul(desen):
    return sorted(glob.glob(os.path.join(GIRDI, '**', desen), recursive=True))

CODE_B64 = '...'
os.makedirs(KOD, exist_ok=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE_B64))).extractall(KOD)
del CODE_B64
S = lambda *a: os.path.join(KOD, *a)
print('kod:', sorted(os.listdir(KOD)), '| girdi:', [p for p in glob.glob(os.path.join(GIRDI, '*'))][:10], flush=True)

# Ayarlar (ortam değişkeniyle değiştirilebilir)
EPOCH = os.environ.get('JIFRAF_LORA_EPOCH', '2')
LR = os.environ.get('JIFRAF_LORA_LR', '2e-4')
RANK = os.environ.get('JIFRAF_LORA_RANK', '64')
SEQ = os.environ.get('JIFRAF_SFT_SEQ', '2048' if not CPU_DENEME else '512')
SURE_DK = float(os.environ.get('JIFRAF_BITIS_DK', 11 * 60)) - 75  # değerlendirme ve birleştirme için pay

# 1) Python ortamı: Kaggle GPU imajında torch/transformers var; peft yoksa kurulur
try:
    import peft  # noqa: F401
except ImportError:
    kos([sys.executable, '-m', 'pip', 'install', '-q', 'peft'])
PY = sys.executable

# 2) Girdiler. İki yol:
#   a) TPU defterinin ya da daha önceki bir LoRA oturumunun hazırladığı sohbet_hf (ozel_tokenlar.json) + sft_veri (meta.json)
#   b) faz 1 MaxText kaydı + tohum HF: küçük bir CPU JAX ortamı kurulup mt2jif -> sozluk_genislet -> hazirla_sft
SOHBET_HF = os.path.join(GECICI, 'sohbet_hf'); FAZ1_HF = os.path.join(GECICI, 'faz1_hf'); SFT_VERI = os.path.join(GECICI, 'sft_veri')
_hazir = [os.path.dirname(p) for p in bul('ozel_tokenlar.json') if os.path.exists(os.path.join(os.path.dirname(p), 'model.safetensors'))
          and os.path.basename(os.path.dirname(p)) == 'sohbet_hf']
if _hazir and not os.path.exists(SOHBET_HF):
    shutil.copytree(_hazir[0], SOHBET_HF)
_faz1hf = [os.path.dirname(p) for p in bul('model.safetensors') if os.path.basename(os.path.dirname(p)) == 'faz1_hf']
if _faz1hf and not os.path.exists(FAZ1_HF):
    shutil.copytree(_faz1hf[0], FAZ1_HF)
VERI = [sorted(p for p in bul(a))[0] for a in ('sohbet_tr.jsonl', 'ajan_json_tr.jsonl') if bul(a)]
TOHUM = [os.path.dirname(p) for p in bul('tohum_hf_ozet.json') if not os.path.exists(os.path.join(os.path.dirname(p), 'ozel_tokenlar.json'))
         and os.path.basename(os.path.dirname(p)) not in ('faz1_hf', 'sohbet_hf')]
FAZ1 = [p for p in bul('checkpoints') if os.path.basename(os.path.dirname(p)) == 'faz1']
TEMIZ = (bul('temiz.jsonl') or [None])[0]
SORULAR = S('degerlendirme', 'sinav_tr', 'tum_sorular.jsonl')
print('VERI', VERI, '| TOHUM', TOHUM[:1], '| FAZ1', FAZ1[:1], '| hazır sohbet_hf', _hazir[:1], '| temiz', TEMIZ, flush=True)

if not os.path.exists(os.path.join(FAZ1_HF, 'model.safetensors')):
    assert TOHUM and FAZ1, 'faz 1 kaydı (.../faz1/checkpoints) ve tohum HF klasörü (tohum_hf_ozet.json) girdi olarak eklenmeli'
    JPY = os.environ.get('JIFRAF_JPY') or os.path.join(GECICI, 'jax_env', 'bin', 'python')
    if not os.path.exists(JPY):  # MaxText kaydını okumak için yalnız CPU JAX + orbax (TPU defteriyle aynı sürümler)
        kos([PY, '-m', 'pip', 'install', '-q', 'uv'])
        kos([PY, '-m', 'uv', 'venv', '-q', '-p', '3.12', '--seed', os.path.dirname(os.path.dirname(JPY))])
        rc, _ = kos([PY, '-m', 'uv', 'pip', 'install', '-q', '--python', JPY, 'jax[cpu]==0.12.1', 'orbax-checkpoint==0.12.13', 'etils',
                     'safetensors', 'sentencepiece', 'protobuf', 'pyarrow', 'numpy'])
        assert rc == 0, 'CPU JAX ortamı kurulamadı'
    rc, _ = kos([JPY, '-u', S('scripts', 'mt2jif.py'), FAZ1[0], os.path.join(GECICI, 'faz1.npz'), os.environ.get('JIFRAF_FAZ1_ADIM', 'son'),
                 '--hf', TOHUM[0], FAZ1_HF], env={**os.environ, 'JAX_PLATFORMS': 'cpu'})
    assert rc == 0, 'mt2jif başarısız'
    os.remove(os.path.join(GECICI, 'faz1.npz'))
if not os.path.exists(os.path.join(SOHBET_HF, 'ozel_tokenlar.json')):
    rc, _ = kos([PY, '-u', S('sohbet', 'sozluk_genislet.py'), '--tok', os.path.join(FAZ1_HF, 'tok_64k.model'), '--hf', FAZ1_HF, '--out', SOHBET_HF])
    assert rc == 0, 'sozluk_genislet başarısız'
_hazir_veri = [os.path.dirname(p) for p in bul('meta.json') if os.path.isdir(os.path.join(os.path.dirname(p), 'train'))]
if not os.path.exists(os.path.join(SFT_VERI, 'meta.json')):
    if _hazir_veri and json.load(open(os.path.join(_hazir_veri[0], 'meta.json'))).get('vocab') == json.load(open(os.path.join(SOHBET_HF, 'ozel_tokenlar.json')))['vocab']:
        shutil.copytree(_hazir_veri[0], SFT_VERI)
    else:
        assert VERI, 'sohbet_tr.jsonl bulunamadı (newaff/jifraf2b-sft-tr-veri girdi olarak eklenmeli)'
        rc, _ = kos([PY, '-u', S('sohbet', 'hazirla_sft.py'), '--veri', *VERI, '--tok', os.path.join(SOHBET_HF, 'tok_64k.model'),
                     '--ozel', os.path.join(SOHBET_HF, 'ozel_tokenlar.json'), '--out', SFT_VERI, '--seq', SEQ, '--sinav', SORULAR])
        assert rc == 0, 'hazirla_sft başarısız'
for f in ('meta.json', 'ornekler.txt'):
    if os.path.exists(os.path.join(SFT_VERI, f)):
        shutil.copy(os.path.join(SFT_VERI, f), os.path.join(CIKTI, 'veri_' + f))

# 3) LoRA eğitimi (önceki oturumun kaydı girdi olarak eklendiyse kaldığı yerden devam eder)
LORA = os.path.join(CIKTI, 'lora')
_onceki = [os.path.dirname(p) for p in bul('egitim.pt') if os.path.basename(os.path.dirname(p)) == 'kayit']
if _onceki and not os.path.exists(os.path.join(LORA, 'kayit')):
    os.makedirs(LORA, exist_ok=True); shutil.copytree(_onceki[0], os.path.join(LORA, 'kayit'))
    print('önceki LoRA kaydı bulundu:', _onceki[0], flush=True)
kalan = SURE_DK - (time.time() - T0) / 60
arg = [PY, '-u', S('sohbet', 'lora_t4.py'), '--hf', SOHBET_HF, '--veri', SFT_VERI, '--out', LORA, '--epoch', EPOCH, '--lr', LR,
       '--rank', RANK, '--alpha', str(2 * int(RANK)), '--azami-dk', f'{max(5.0, kalan):.0f}']
if CPU_DENEME:
    arg += ['--toplu-token', '2048', '--birikim', '2', '--eval-aralik', '20', '--kayit-aralik', '20']
    if os.environ.get('JIFRAF_LORA_ADIM'):
        arg += ['--azami-adim', os.environ['JIFRAF_LORA_ADIM']]
rc, _ = kos(arg)
assert rc == 0, 'lora_t4 başarısız'
BIRLESIK = os.path.join(LORA, 'birlesik')
if not os.path.exists(os.path.join(BIRLESIK, 'model.safetensors')):
    print('[bitti] eğitim bu oturumda bitmedi; bu oturumun çıktısını girdi yapıp defteri yeniden çalıştırınca devam eder', flush=True)
    sys.exit(0)
SFT_HF = os.path.join(CIKTI, 'sft_hf')
if os.path.exists(SFT_HF):
    shutil.rmtree(SFT_HF)
shutil.move(BIRLESIK, SFT_HF)

# 4) Değerlendirme (GPU): val kaybı, sinav_tr taban + sohbet protokolü, 50 sohbet
DEGER = os.path.join(CIKTI, 'deger')
arg = [PY, '-u', S('sohbet', 'degerlendir.py'), '--model', f'faz1={FAZ1_HF}', '--model', f'sft_lora={SFT_HF}', '--sorular', SORULAR,
       '--sohbet', S('sohbet', 'sohbet_50.jsonl'), '--val', os.path.join(SFT_VERI, 'val'), '--out', DEGER,
       '--azami-yeni', os.environ.get('JIFRAF_AZAMI_YENI', '256')]
if TEMIZ:
    arg += ['--temiz', TEMIZ]
rc, _ = kos(arg)
print('değerlendirme rc', rc, flush=True)
if os.path.exists(os.path.join(DEGER, 'deger.json')):
    D = json.load(open(os.path.join(DEGER, 'deger.json')))
    print('[özet]', json.dumps(D['sonuc'], ensure_ascii=False)[:3000], flush=True)
    print('[özet] elle okunacak sohbetler:', os.path.join(DEGER, 'sohbet_cikti.md'), flush=True)
print('[bitti]', round((time.time() - T0) / 60, 1), 'dk', flush=True)
