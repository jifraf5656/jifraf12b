import os, sys, subprocess, json, time, glob, shutil, signal, re, base64, io, zipfile, math
T0 = time.time()
KOK = os.environ.get('JIFRAF_KOK', '/kaggle/working')
GIRDI = os.environ.get('JIFRAF_GIRDI', '/kaggle/input')
CPU_DENEME = os.environ.get('JIFRAF_CPU_DENEME') == '1'
GECICI = os.environ.get('JIFRAF_GECICI', '/tmp' if not CPU_DENEME else os.path.join(KOK, 'gecici'))
KOD = os.path.join(GECICI, 'jifraf_kod')
CIKTI = os.path.join(KOK, 'sft_cikti')
os.makedirs(CIKTI, exist_ok=True); os.makedirs(GECICI, exist_ok=True)

def kos(cmd, env=None, cwd=None):
    p = subprocess.Popen(cmd, env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    son = []
    for line in p.stdout:
        son = (son + [line])[-40:]
        if not (line.startswith(('W1', 'I1', 'WARNING:root', 'I0000', 'W0000')) or 'CLEANUP' in line) or 'completed step' in line:
            print(line, end='', flush=True)
    return p.wait(), son

def bul(desen):
    return sorted(glob.glob(os.path.join(GIRDI, '**', desen), recursive=True))

CODE_B64 = '...'
os.makedirs(KOD, exist_ok=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE_B64))).extractall(KOD)
del CODE_B64
print('kod:', sorted(os.listdir(KOD)), '| girdi:', [p for p in glob.glob(os.path.join(GIRDI, '*'))][:10], flush=True)

# Ayarlar (ortam değişkeniyle değiştirilebilir)
EPOCH = float(os.environ.get('JIFRAF_SFT_EPOCH', 3))
LR = os.environ.get('JIFRAF_SFT_LR', '2e-5')
GLOBAL_DIZI = int(os.environ.get('JIFRAF_SFT_GLOBAL', 64))        # optimizasyon adımı başına 2048'lik paketli dizi
SEQ = int(os.environ.get('JIFRAF_SFT_SEQ', 2048 if not CPU_DENEME else 512))
SISTEM_ORAN = os.environ.get('JIFRAF_SFT_SISTEM_ORAN', '0.5')
NCIP = 8 if not CPU_DENEME else 1

# 1) KURAL: bu çekirdek TPU'ya DOKUNMAZ (jax/torch_xla import yok). TPU yalnız eğitim alt sürecinde açılır.
MT = os.path.join(GECICI, 'maxtext'); MTV = os.path.join(GECICI, 'mt_env'); MTPY = os.path.join(MTV, 'bin', 'python')
if CPU_DENEME:
    MT, MTV = os.environ['JIFRAF_MT'], os.environ['JIFRAF_MTV']; MTPY = os.path.join(MTV, 'bin', 'python')
if not os.path.exists(MTPY):
    t = time.time()
    kos([sys.executable, '-m', 'pip', 'install', '-q', 'uv'])
    kos(['git', 'clone', '-q', 'https://github.com/AI-Hypercomputer/maxtext.git', MT])
    kos(['git', '-C', MT, 'checkout', '-q', '4b5b24c9217aea125c5574b60fb74593cddf8459'])
    kos([sys.executable, '-m', 'uv', 'venv', '-q', '-p', '3.12', '--seed', MTV])
    rc, _ = kos([sys.executable, '-m', 'uv', 'pip', 'install', '-q', '--python', MTPY, '-e', MT + '[tpu]', 'safetensors', 'sentencepiece'])
    print('maxtext kurulum', rc, round((time.time() - t) / 60, 1), 'dk', flush=True)
# Yamalar (idempotent): logits_dense bias (faz 1 ile aynı) + ön-belirteçlenmiş SFT parquet yolu (yalnız asistan kaybı)
rc, _ = kos([MTPY, os.path.join(KOD, 'sohbet', 'maxtext_yama.py'), MT])
assert rc == 0, 'maxtext yaması başarısız'
CPU_ENV = {**os.environ, 'JAX_PLATFORMS': 'cpu'}

# 2) Girdiler
VERI = [p for p in bul('sohbet_tr.jsonl') + bul('ajan_json_tr.jsonl')]
assert any(p.endswith('sohbet_tr.jsonl') for p in VERI), 'sohbet_tr.jsonl bulunamadı (newaff/jifraf2b-sft-tr-veri girdi olarak eklenmeli)'
VERI = [sorted(p for p in VERI if p.endswith(a))[0] for a in ('sohbet_tr.jsonl', 'ajan_json_tr.jsonl') if any(p.endswith(a) for p in VERI)]
TOHUM = [os.path.dirname(p) for p in bul('tohum_hf_ozet.json') if not os.path.exists(os.path.join(os.path.dirname(p), 'ozel_tokenlar.json'))]
assert TOHUM, 'tohum HF klasörü (tohum_hf_ozet.json) bulunamadı (faz 1 hazırlık çıktısı eklenmeli)'
TOHUM = TOHUM[0]
FAZ1 = [p for p in bul('checkpoints') if os.path.basename(os.path.dirname(p)) == 'faz1']
assert FAZ1, 'faz 1 kaydı (.../faz1/checkpoints) bulunamadı'
FAZ1 = FAZ1[0]
FAZ1_ADIM = os.environ.get('JIFRAF_FAZ1_ADIM', 'son')
TEMIZ = (bul('temiz.jsonl') or [None])[0]
SORULAR = os.path.join(KOD, 'degerlendirme', 'sinav_tr', 'tum_sorular.jsonl')
print('VERI', VERI, '| TOHUM', TOHUM, '| FAZ1', FAZ1, FAZ1_ADIM, '| temiz', TEMIZ, flush=True)
RUN = os.path.join(KOK, 'run')
onceki = [p for p in bul('checkpoints') if os.path.basename(os.path.dirname(p)) == 'sft']
if onceki and not os.path.exists(os.path.join(RUN, 'sft', 'checkpoints')):
    print('önceki SFT oturumu bulundu, kopyalanıyor:', onceki[0], flush=True)
    shutil.copytree(os.path.dirname(onceki[0]), os.path.join(RUN, 'sft'), dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('*.orbax-checkpoint-tmp*'))

# 3) Hazırlık (CPU alt süreçleri): faz 1 -> HF, sözlüğe sohbet tokenları, HF -> MaxText, veri
FAZ1_HF = os.path.join(GECICI, 'faz1_hf'); SOHBET_HF = os.path.join(GECICI, 'sohbet_hf')
SFT_MT = os.path.join(GECICI, 'sft_baslangic'); SFT_VERI = os.path.join(GECICI, 'sft_veri')
S = lambda *a: os.path.join(KOD, *a)
if not os.path.exists(os.path.join(FAZ1_HF, 'model.safetensors')):
    rc, _ = kos([MTPY, '-u', S('scripts', 'mt2jif.py'), FAZ1, os.path.join(GECICI, 'faz1.npz'), FAZ1_ADIM, '--hf', TOHUM, FAZ1_HF], env=CPU_ENV)
    assert rc == 0, 'mt2jif (faz 1) başarısız'
    os.remove(os.path.join(GECICI, 'faz1.npz'))
if not os.path.exists(os.path.join(SOHBET_HF, 'ozel_tokenlar.json')):
    rc, _ = kos([MTPY, '-u', S('sohbet', 'sozluk_genislet.py'), '--tok', os.path.join(TOHUM, 'tok_64k.model'), '--hf', FAZ1_HF, '--out', SOHBET_HF])
    assert rc == 0, 'sozluk_genislet başarısız'
OZ = json.load(open(os.path.join(SOHBET_HF, 'ozel_tokenlar.json')))
if not os.path.exists(os.path.join(SFT_MT, '0', 'items')):
    rc, _ = kos([MTPY, '-u', S('scripts', 'hf2mt.py'), SOHBET_HF, SFT_MT, os.path.join(SOHBET_HF, 'logit_bias.npy')], env=CPU_ENV)
    assert rc == 0, 'hf2mt başarısız'
if not os.path.exists(os.path.join(SFT_VERI, 'meta.json')):
    ek = ['--azami-ornek', '400'] if CPU_DENEME and os.environ.get('JIFRAF_AZAMI_ORNEK') else []
    rc, _ = kos([MTPY, '-u', S('sohbet', 'hazirla_sft.py'), '--veri', *VERI, '--tok', os.path.join(SOHBET_HF, 'tok_64k.model'),
                 '--ozel', os.path.join(SOHBET_HF, 'ozel_tokenlar.json'), '--out', SFT_VERI, '--seq', str(SEQ),
                 '--sistem-oran', SISTEM_ORAN, '--sinav', SORULAR, *ek])
    assert rc == 0, 'hazirla_sft başarısız'
META = json.load(open(os.path.join(SFT_VERI, 'meta.json')))
for f in ('meta.json', 'ornekler.txt'):
    shutil.copy(os.path.join(SFT_VERI, f), os.path.join(CIKTI, 'veri_' + f))
print('[veri]', json.dumps({k: META[k] for k in ('train', 'val', 'atilan', 'train_token', 'asistan_orani', 'paketli_dizi_tahmini', 'sizan_soru_sayisi')}, ensure_ascii=False), flush=True)

# 4) SFT eğitimi (MaxText, TPU). Kayıp yalnız asistan tokenlarında: targets'ta kayıp dışı konumlar OZ['maske'].
V = OZ['vocab']
MODEL = ['model_name=qwen3-0.6b', f'vocab_size={V}', 'logits_via_embedding=false', 'override_model_config=True', 'scan_layers=true']
if CPU_DENEME:
    MODEL += ['base_emb_dim=64', 'base_num_query_heads=4', 'base_num_kv_heads=2', 'base_mlp_dim=192', 'base_num_decoder_layers=2', 'head_dim=16']
PAKET = META['paketli_dizi_tahmini']
ADIM = max(1, int(EPOCH * PAKET / GLOBAL_DIZI)) if not os.environ.get('JIFRAF_SFT_ADIM') else int(os.environ['JIFRAF_SFT_ADIM'])
EVAL_ARALIK = max(1, ADIM // int(os.environ.get('JIFRAF_SFT_EVAL_SAYISI', 6)))
print(f'[sft] paketli dizi ~{PAKET}, global {GLOBAL_DIZI} dizi x {SEQ}, {EPOCH} epoch -> {ADIM} adım, eval her {EVAL_ARALIK} adımda', flush=True)

def egit(pdb, ga):
    args = [MTPY, '-u', '-m', 'maxtext.trainers.post_train.sft.train_sft_native', os.path.join(MT, 'src/maxtext/configs/base.yml'), *MODEL,
            'run_name=sft', f'base_output_directory={RUN}', f'steps={ADIM}', f'learning_rate_schedule_steps={ADIM}',
            f'num_epoch={math.ceil(EPOCH * 1.5) + 2}',  # adımı 'steps' belirler; paket sayısı tahmin olduğundan yineleyici erken tükenmesin
            'dataset_type=grain', 'grain_file_type=parquet', f'grain_train_files={SFT_VERI}/train/*.parquet',
            f'grain_eval_files={SFT_VERI}/val/*.parquet', "train_data_columns=['inputs','targets']", "eval_data_columns=['inputs','targets']",
            'tokenize_train_data=false', 'tokenize_eval_data=false', 'packing=true', 'grain_worker_count=1',
            'tokenizer_type=sentencepiece', f'tokenizer_path={os.path.join(SOHBET_HF, "tok_sohbet.model")}',
            f'per_device_batch_size={pdb}', f'gradient_accumulation_steps={ga}', f'max_target_length={SEQ}',
            f'eval_interval={EVAL_ARALIK}', 'eval_steps=-1',
            'opt_type=muon', 'muon_consistent_rms=0.2', f'muon_weight_decay={os.environ.get("JIFRAF_SFT_WD", "0.1")}',
            'adam_b2=0.95', 'adam_weight_decay=0.0', f'learning_rate={LR}', 'lr_schedule_type=wsd', 'warmup_steps_fraction=0.03',
            'wsd_decay_steps_fraction=0.3', 'learning_rate_final_fraction=0.1',
            'enable_checkpointing=true', f'checkpoint_period={EVAL_ARALIK}', 'max_num_checkpoints_to_keep=2',
            f'load_parameters_path={SFT_MT}/0/items',  # run dizininde kayıt varsa MaxText ondan devam eder
            'enable_tensorboard=false', 'log_period=10', 'remat_policy=full', 'skip_jax_distributed_system=True']
    if CPU_DENEME:
        args += ['hardware=cpu', 'log_period=1']
    env = {**os.environ, 'JIFRAF_SFT_MASKE': str(OZ['maske']), **({'JAX_PLATFORMS': 'cpu'} if CPU_DENEME else {})}
    print(f'[egit] pdb {pdb} ga {ga}', flush=True)
    p = subprocess.Popen(args, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
    BITIS = T0 + float(os.environ.get('JIFRAF_BITIS_DK', 7 * 60 + 30)) * 60
    durum = {'pdb': pdb, 'ga': ga, 'adim': [], 'eval': [], 'oom': False, 'durdu': None}
    son = []
    gunluk = open(os.path.join(CIKTI, f'maxtext_{int(time.time())}.log'), 'w')  # tam MaxText günlüğü
    for line in p.stdout:
        son = (son + [line])[-60:]
        gunluk.write(line)
        if 'run out of training data' in line:
            durum['veri_bitti'] = True; print(line, end='', flush=True)
        m = re.search(r'completed step: (\d+), seconds: ([\d.]+), TFLOP/s/device: ([\d.]+), Tokens/s/device: ([\d.]+), total_weights: (\d+), loss: ([\d.]+)', line)
        if m:
            s, tps, w, loss = int(m[1]), float(m[4]), int(m[5]), float(m[6])
            durum['adim'].append([s, loss, w])
            if s % 20 == 0 or s < 3:
                print(f'[adım {s}/{ADIM}] kayıp {loss:.4f} | asistan token {w} | {tps*NCIP:.0f} tok/s', flush=True)
        if 'Completed eval after train step' in line or 'RESOURCE_EXHAUSTED' in line or 'Traceback' in line or 'Finished saving checkpoint' in line:
            print(line, end='', flush=True)
            m = re.search(r'Completed eval after train step (\d+), loss=([\d.]+).*?total_weights=([\d.]+)', line)
            if m:
                durum['eval'].append({'adim': int(m[1]), 'kayip': float(m[2]), 'token': float(m[3])})
            if 'RESOURCE_EXHAUSTED' in line:
                durum['oom'] = True
        if time.time() > BITIS:
            durum['durdu'] = 'sure'; print('[bekçi] süre doldu, durduruluyor (son kayıttan sonraki oturumda devam)', flush=True)
            os.killpg(p.pid, signal.SIGKILL); break
    gunluk.close()
    durum['rc'] = p.wait(); durum['son'] = [l[:300] for l in son[-15:]]
    return durum

SONUC = []
CK = os.path.join(RUN, 'sft', 'checkpoints')
def kayitlar():
    return sorted((int(d) for d in os.listdir(CK) if d.isdigit()), key=int) if os.path.exists(CK) else []
if not kayitlar() or kayitlar()[-1] < ADIM - 1:
    for pdb in ([8, 4, 2] if not CPU_DENEME else [4]):
        ga = max(1, GLOBAL_DIZI // (NCIP * pdb))
        d = egit(pdb, ga)
        SONUC.append({k: v for k, v in d.items() if k != 'adim'} | {'adim_son': d['adim'][-5:], 'adim_n': len(d['adim'])})
        if d['oom'] and not d['adim']:
            print('[bekçi] bellek yetmedi, daha küçük parti', flush=True); continue
        break
print('kayıtlar:', kayitlar(), flush=True)
json.dump({'sonuc': SONUC, 'adim_hedef': ADIM, 'meta': META, 'sure_dk': round((time.time() - T0) / 60, 1)},
          open(os.path.join(CIKTI, f'egitim_{int(time.time())}.json'), 'w'), indent=1, ensure_ascii=False)
if not kayitlar() or kayitlar()[-1] < ADIM - 1:
    if any(d.get('veri_bitti') for d in SONUC):
        print('[bitti] eğitim verisi adım hedefinden önce tükendi; JIFRAF_SFT_ADIM ile daha az adım verin', flush=True)
    else:
        print('[bitti] eğitim tamamlanmadı; bu oturumun çıktısını girdi yapıp defteri yeniden çalıştırınca devam eder', flush=True)
    sys.exit(0)

# 5) Son kayıt -> HF (sohbet sözlüğüyle)
SFT_HF = os.path.join(CIKTI, 'sft_hf')
if not os.path.exists(os.path.join(SFT_HF, 'model.safetensors')):
    rc, _ = kos([MTPY, '-u', S('scripts', 'mt2jif.py'), CK, os.path.join(GECICI, 'sft.npz'), 'son', '--hf', SOHBET_HF, SFT_HF], env=CPU_ENV)
    assert rc == 0, 'mt2jif (SFT) başarısız'

# 6) Değerlendirme (CPU, torch ortamı): val kaybı (MaxText eval ile aynı olmalı), sinav_tr taban + sohbet, 50 sohbet
TPY = os.environ.get('JIFRAF_TPY') or os.path.join(GECICI, 'torch_env', 'bin', 'python')
if not os.path.exists(TPY):
    kos([sys.executable, '-m', 'uv', 'venv', '-q', '-p', '3.12', '--seed', os.path.dirname(os.path.dirname(TPY))])
    kos([sys.executable, '-m', 'uv', 'pip', 'install', '-q', '--python', TPY, '--index-url', 'https://download.pytorch.org/whl/cpu', 'torch'])
    kos([sys.executable, '-m', 'uv', 'pip', 'install', '-q', '--python', TPY, 'transformers', 'sentencepiece', 'safetensors', 'pyarrow', 'numpy', 'protobuf'])
DEGER = os.path.join(CIKTI, 'deger')
arg = [TPY, '-u', S('sohbet', 'degerlendir.py'), '--model', f'faz1={FAZ1_HF}', '--model', f'sft={SFT_HF}', '--sorular', SORULAR,
       '--sohbet', S('sohbet', 'sohbet_50.jsonl'), '--val', os.path.join(SFT_VERI, 'val'), '--out', DEGER, '--cihaz', 'cpu',
       '--azami-yeni', os.environ.get('JIFRAF_AZAMI_YENI', '256')]
if TEMIZ:
    arg += ['--temiz', TEMIZ]
rc, _ = kos(arg, env={**os.environ, 'JAX_PLATFORMS': 'cpu'})
print('değerlendirme rc', rc, flush=True)
if os.path.exists(os.path.join(DEGER, 'deger.json')):
    D = json.load(open(os.path.join(DEGER, 'deger.json')))
    son_eval = [e for s in SONUC for e in s.get('eval', [])][-1:]
    print('[özet] MaxText son eval:', son_eval, '| torch val:', D['sonuc'].get('sft', {}).get('val'), flush=True)
    print('[özet]', json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'val'} for k, v in D['sonuc'].items()}, ensure_ascii=False)[:3000], flush=True)
    print('[özet] elle okunacak sohbetler:', os.path.join(DEGER, 'sohbet_cikti.md'), flush=True)
print('[bitti]', round((time.time() - T0) / 60, 1), 'dk', flush=True)
