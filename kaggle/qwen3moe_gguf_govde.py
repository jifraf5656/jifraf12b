# Budanmış Qwen3-30B-A3B (REAP, katman başına 48 uzman) -> Q3_H128 GGUF + Türkçe bpb + CPU hızı (Kaggle CPU).
# Bu dosya qwen3moe_gguf.py'nin gövdesidir; qwen3moe_gguf_kur.py kodu (CODE_B64) başına ekleyip tek hücre yapar.
#
# Girdi veri setleri (Add Input):
#   - REAP sonuç veri seti (ör. newaff/jifraf-reap-qwen3-sonuc): reap_puanlari.json (zorunlu), ozet.json,
#     belge_nll_48.npz (eşli bpb karşılaştırması için).
#   - REAP'in kullandığı değerlendirme dosyası (ozet.json'daki adla aranır, ör. tr.jsonl); yoksa bpb atlanır.
# Internet On. Hızlandırıcı gerekmez (Q3_H128 çekirdekleri yalnız CPU).
# Ortam değişkenleri: JIFRAF_QWEN (HF depo, varsayılan ozet.json'daki model), JIFRAF_UZMAN (48),
#   JIFRAF_EVAL (değerlendirme dosyası yolu), JIFRAF_BELGE (ilk N belge), JIFRAF_GOMME (q4_k), JIFRAF_CIKIS (q6_k).
import os, sys, subprocess, json, time, glob, shutil, base64, io, zipfile

T0 = time.time()
KOK = os.environ.get('JIFRAF_KOK', '/kaggle/working')
GIRDI = os.environ.get('JIFRAF_GIRDI', '/kaggle/input')
GECICI = os.environ.get('JIFRAF_TMP', '/tmp')
K = int(os.environ.get('JIFRAF_UZMAN', '48'))
GOMME = os.environ.get('JIFRAF_GOMME', 'q4_k')
CIKIS = os.environ.get('JIFRAF_CIKIS', 'q6_k')
NCPU = os.cpu_count() or 4
KOD = os.path.join(GECICI, 'jifraf_kod')
LL = os.path.join(GECICI, 'llama.cpp')
SONUC = {'baslangic': time.strftime('%Y-%m-%d %H:%M:%S'), 'cpu': NCPU, 'uzman': K}


def log(*a):
    print(f'[{(time.time() - T0) / 60:6.1f} dk]', *a, flush=True)


def kos(cmd, cwd=None, kayit=None, env=None):
    log('$', ' '.join(map(str, cmd))[:300])
    p = subprocess.Popen(list(map(str, cmd)), cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, bufsize=1)
    son = []
    f = open(kayit, 'w') if kayit else None
    for line in p.stdout:
        son = (son + [line])[-60:]
        if f:
            f.write(line)
        if not line.startswith(('llama_model_loader: - kv', 'llama_model_loader: - tensor', 'load_tensors:   ')):
            print(line, end='', flush=True)
    if f:
        f.close()
    r = p.wait()
    if r:
        raise RuntimeError(f'komut başarısız ({r}): {cmd[0]}\n' + ''.join(son[-20:]))
    return ''.join(son)


def bul(desen):
    return sorted(glob.glob(os.path.join(GIRDI, '**', desen), recursive=True))


def kaydet():
    SONUC['sure_dk'] = round((time.time() - T0) / 60, 1)
    with open(os.path.join(KOK, 'qwen3moe_sonuc.json'), 'w') as f:
        json.dump(SONUC, f, indent=1, ensure_ascii=False)


# 1) kod
if os.path.exists(KOD):
    shutil.rmtree(KOD)
zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE_B64))).extractall(KOD)
log('kod açıldı:', sorted(os.listdir(KOD)))

# 2) REAP girdileri
reap = bul('reap_puanlari.json')
if not reap:
    raise SystemExit('reap_puanlari.json bulunamadı: REAP sonuç veri setini girdi olarak ekleyin')
reap = reap[0]
rdiz = os.path.dirname(reap)
ozet = {}
if os.path.exists(os.path.join(rdiz, 'ozet.json')):
    ozet = json.load(open(os.path.join(rdiz, 'ozet.json')))
MODEL = os.environ.get('JIFRAF_QWEN') or ozet.get('model') or 'Qwen/Qwen3-30B-A3B'
esli = os.path.join(rdiz, f'belge_nll_{K}.npz')
esli = esli if os.path.exists(esli) else None
ev = os.environ.get('JIFRAF_EVAL')
if not ev:
    ad = os.path.basename(ozet.get('degerlendirme', {}).get('dosya', 'tr.jsonl'))
    aday = bul(ad)
    aday = [p for p in aday if 'val_bagimsiz' in p] or aday
    ev = aday[0] if aday else None
SONUC.update({'model': MODEL, 'reap': reap, 'esli': esli, 'eval': ev,
              'reap_bpb': ozet.get('sonuc', {}).get(str(K), {}).get('bpb'),
              'reap_bpb_128': ozet.get('sonuc', {}).get('128', {}).get('bpb')})
log('model', MODEL, '| reap', reap, '| eval', ev, '| eşli', esli)

# 3) llama.cpp (08c00f2 + Q3_H128 yaması)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'safetensors', 'huggingface_hub', 'tokenizers'], check=True)
if not os.path.exists(os.path.join(LL, 'build/bin/llama-bench')):
    if os.path.exists(LL):
        shutil.rmtree(LL)
    kos(['git', 'clone', '-q', 'https://github.com/ggml-org/llama.cpp', LL])
    kos(['git', 'checkout', '-q', '08c00f2'], cwd=LL)
    kos(['git', 'apply', os.path.join(KOD, 'llama_cpp/llama-cpp-jifraf-w3h128.patch')], cwd=LL)
    kos(['cmake', '-B', 'build', '-DCMAKE_BUILD_TYPE=Release', '-DGGML_NATIVE=ON', '-DLLAMA_CURL=OFF',
         '-DLLAMA_OPENSSL=OFF'], cwd=LL)
    kos(['cmake', '--build', 'build', '-j', str(NCPU), '--target', 'llama', 'llama-bench', 'llama-completion',
         'llama-quantize'], cwd=LL)
B = os.path.join(LL, 'build/bin')
kos(['g++', '-O2', '-std=c++17', os.path.join(KOD, 'llama_cpp/jif_nll.cpp'), '-Iinclude', '-Iggml/include',
     '-Lbuild/bin', '-lllama', '-lggml', '-lggml-base', f'-Wl,-rpath,{B}', '-o', os.path.join(B, 'jif_nll')], cwd=LL)
SONUC['cpu_bayraklari'] = [x for x in open('/proc/cpuinfo').read().split('flags')[1].split('\n')[0].split()
                          if x in ('avx2', 'avx512f', 'avx512_vnni', 'avx_vnni', 'f16c', 'fma')]

# 4) dönüştürme: parçalar gerektikçe indirilir, işi bitince silinir
HF = os.path.join(GECICI, 'qwen3_hf')
GG = os.path.join(KOK, f'qwen3_30b_a3b_reap{K}_q3h128_{GOMME}_{CIKIS}.gguf')
if not os.path.exists(GG):
    t = time.time()
    cikti = kos([sys.executable, '-u', os.path.join(KOD, 'scripts/jif2gguf.py'), '--llama-cpp', LL, '--hf', HF,
                 '--hf-depo', MODEL, '--sil-parca', '--reap', reap, '--uzman', K, '--gomme-tip', GOMME,
                 '--cikis-tip', CIKIS, '--cikis', GG], kayit=os.path.join(KOK, 'donusum.log'))
    try:
        SONUC['donusum'] = json.loads(cikti[cikti.index('{'):cikti.rindex('}') + 1])
    except ValueError:
        SONUC['donusum'] = {'uyari': 'özet okunamadı, donusum.log'}
    SONUC['donusum_dk'] = round((time.time() - t) / 60, 1)
SONUC['gguf_bayt'] = os.path.getsize(GG)
log('GGUF', GG, f"{SONUC['gguf_bayt'] / 2**30:.2f} GiB")
kaydet()

# 5) sözlük denetimi: resmi dönüştürücünün --vocab-only çıktısıyla aynı mı (eksik dosyada atlanır)
try:
    sys.path.insert(0, os.path.join(LL, 'gguf-py'))
    import gguf
    vo, vd = os.path.join(GECICI, 'vocab_resmi.gguf'), os.path.join(GECICI, 'vocab_hf')
    os.makedirs(vd, exist_ok=True)                        # ağırlıksız kopya: index.json silinmiş parçaları aratır
    for f in os.listdir(HF):
        if f.endswith('.json') and f != 'model.safetensors.index.json' or f.endswith('.txt'):
            shutil.copy(os.path.join(HF, f), vd)
    kos([sys.executable, os.path.join(LL, 'convert_hf_to_gguf.py'), vd, '--vocab-only', '--outfile', vo])
    ra, rb = gguf.GGUFReader(vo), gguf.GGUFReader(GG)
    fark = []
    for k, f in ra.fields.items():
        if not k.startswith('tokenizer.'):
            continue
        g = rb.fields.get(k)
        if g is None:
            fark.append(f'{k}: bizde yok')
        elif [bytes(f.parts[i]) for i in f.data] != [bytes(g.parts[i]) for i in g.data]:
            fark.append(f'{k}: farklı')
    SONUC['sozluk_resmi_ile'] = 'aynı' if not fark else fark
except Exception as e:
    SONUC['sozluk_resmi_ile'] = f'denetlenemedi: {type(e).__name__}: {e}'[:300]
log('sözlük:', SONUC['sozluk_resmi_ile'])
kaydet()

# 6) örnek üretim (açgözlü)
try:
    SONUC['ornek'] = subprocess.run([os.path.join(B, 'llama-completion'), '-m', GG, '-p',
                                     'Türkiye Cumhuriyeti 1923 yılında', '-n', '48', '--temp', '0', '-t', str(NCPU),
                                     '-no-cnv'], capture_output=True, text=True, timeout=1800).stdout[-600:]
except Exception as e:
    SONUC['ornek'] = f'{type(e).__name__}'
log('örnek:', SONUC['ornek'])

# 7) hız (llama-bench; pp512 / tg128, bağlam 0 ve 2048)
try:
    out = subprocess.run([os.path.join(B, 'llama-bench'), '-m', GG, '-t', str(NCPU), '-p', '512', '-n', '128',
                          '-d', '0,2048', '-r', '2', '-o', 'json'], capture_output=True, text=True, timeout=5400)
    SONUC['hiz'] = [{k: r.get(k) for k in ('n_prompt', 'n_gen', 'n_depth', 'avg_ts', 'stddev_ts')}
                    for r in json.loads(out.stdout)]
except Exception as e:
    SONUC['hiz'] = f'ölçülemedi: {type(e).__name__}'
log('hız:', SONUC['hiz'])
kaydet()

# 8) Türkçe bpb (REAP ile aynı ölçü; belge_nll_K.npz varsa eşli fark)
if ev:
    cmd = [sys.executable, '-u', os.path.join(KOD, 'scripts/q3moe_bpb.py'), '--gguf', GG, '--jif-nll',
           os.path.join(B, 'jif_nll'), '--tokenizer', HF, '--eval', ev, '--threads', NCPU,
           '--out', os.path.join(KOK, 'bpb.json'), '--belge-nll', os.path.join(KOK, f'belge_nll_q3_{K}.npz')]
    dg = ozet.get('degerlendirme', {})
    cmd += ['--pencere', dg.get('pencere_boyu', 1024), '--adim', dg.get('adim', 512)]
    if os.environ.get('JIFRAF_BELGE'):
        cmd += ['--belge', os.environ['JIFRAF_BELGE']]
    if esli:
        cmd += ['--esli', esli]
    try:
        kos(cmd)
        SONUC['bpb'] = json.load(open(os.path.join(KOK, 'bpb.json')))
    except Exception as e:
        SONUC['bpb'] = f'ölçülemedi: {e}'[:500]
else:
    SONUC['bpb'] = 'değerlendirme dosyası yok (JIFRAF_EVAL ya da girdi veri seti)'
kaydet()
log('bitti')
print(json.dumps(SONUC, indent=1, ensure_ascii=False))
