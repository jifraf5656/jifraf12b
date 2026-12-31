# Uzun onarım: REAP ile 48 uzmana budanmış Qwen3-30B-A3B-Base'i Kaggle TPU v5e-8'de 1B token (TR %80 / EN %20) eğit.
# Oturumlar arası devam eder: her oturum son kayıttan başlar, süre dolmadan temiz durur, son kaydı uzak depoya yükler.
#
# Kaggle ayarları: Accelerator TPU v5e-8, Internet On, girdi newaff/jifraf-reap-qwen3-sonuc (reap_puanlari.json).
# Kaggle sırları (Add-ons > Secrets). Kodda hiçbir anahtar, depo adı ya da kullanıcı adı yok; hepsi buradan okunur:
#   Hugging Face (varsayılan): HF_TOKEN (yazma izinli), JIFRAF_HF_DEPO (ör. kullanici/jifraf-onarim-kayit; özel açılır)
#   Kaggle Dataset (JIFRAF_KAYIT_HEDEF=kaggle sırrı ya da ortam değişkeniyle): KAGGLE_USERNAME, KAGGLE_KEY,
#     JIFRAF_KAGGLE_VERI (ör. kullanici/jifraf-onarim-kayit; özel açılır)
#
# Model ve eğitim: MaxText a652251, maxtext_muon + all_to_all, bf16 ağırlık/gradyan/momentum + stokastik yuvarlama,
# pdb 4 x 8 çip x 2048 = 65.536 tok/adım, 15.261 adım (1,0B token), WSD (ısınma %2, sönüm son %10), lr 2e-5.
# Her 763 adımda (~50M token): TR bpb (reap_qwen3.py ile aynı 249 belge) ve sinav_tr (400 soru, eq1a ölçüsü).
# Kayıt: her 1526 adımda (~100M token) bir ve oturum sonunda. Kayıt ≈ 50 GB (ağırlık + Muon momentumu).
#
# Oturum akışı:
#   1) uzak depodan durum/ ve son.json okunur; kayıt varsa indirilir (yoksa ilk oturum: HF'den indir + 48 uzmana dönüştür)
#   2) MaxText kurulur (önceki oturumun sürüm kilidiyle), veri uzak depodan indirilir (ilk oturumda hazırlanıp yüklenir)
#   3) eğitim; arka planda her yeni kayıt yüklenir. Bekçi, yükleme süresini ayırarak dur dosyasını bırakır:
#      adım biter, MaxText son kaydı alır, süreç çıkar, son kayıt yüklenir, durum/ yazılır.
# Çıktı: /kaggle/working/onarim_uzun/{tr_bpb.jsonl, sinav_tr.jsonl, ozet.md, oturum_*.json, log_*.txt}
import base64, glob, io, json, os, re, shutil, signal, subprocess, sys, threading, time, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

T0 = time.time()
KOK = os.environ.get('JIFRAF_KOK', '/kaggle/working/onarim_uzun'); os.makedirs(KOK, exist_ok=True)
GIRDI = os.environ.get('JIFRAF_GIRDI', '/kaggle/input')
BITIS_DK = float(os.environ.get('JIFRAF_BITIS_DK', 8 * 60 + 40))   # her şeyin (son yükleme dahil) bitmesi gereken an
MODEL = os.environ.get('JIFRAF_MODEL', 'Qwen/Qwen3-30B-A3B-Base')
K = int(os.environ.get('JIFRAF_K', 48))
TOK_M = float(os.environ.get('JIFRAF_TOK_M', 1000))                 # toplam eğitim tokenı (milyon); oturumlar arasında DEĞİŞMEZ
PDB = int(os.environ.get('JIFRAF_PDB', 4))
GA = int(os.environ.get('JIFRAF_GA', 1))
SEQ = int(os.environ.get('JIFRAF_SEQ', 2048))
LR = os.environ.get('JIFRAF_LR', '2e-5')
ISINMA = os.environ.get('JIFRAF_ISINMA', '0.02')                  # ısınma payı (WSD)
OPT = os.environ.get('JIFRAF_OPT', 'muon')                         # muon | adamw
EVAL_HER_M = float(os.environ.get('JIFRAF_EVAL_HER_M', 50))
KAYIT_HER_M = float(os.environ.get('JIFRAF_KAYIT_HER_M', 100))
YEREL_KAYIT = int(os.environ.get('JIFRAF_YEREL_KAYIT', 2))         # diskte tutulan kayıt sayısı (yüklenirken silinmesin)
MT_COMMIT = 'a652251'
MT, MTV = '/tmp/maxtext', '/tmp/mt_env'; MTPY = os.path.join(MTV, 'bin', 'python')
KOD = '/tmp/onarim_uzun_kod'
HF, CKPT, VERI, IDX, RUN = '/tmp/qwen_hf', '/tmp/q48', '/tmp/veri', '/tmp/idx', '/tmp/run'
JAXC = '/tmp/jax_cache'
RUN_AD = 'onarim_uzun'
CPU = os.environ.get('JIFRAF_CPU_DENEME') == '1'
if CPU:   # koşucunun kendisini sınamak için (scripts/onarim/test_uzun_cpu.py)
    MT, MTV = os.environ['JIFRAF_MT'], os.environ['JIFRAF_MTV']; MTPY = os.path.join(MTV, 'bin', 'python')
    MODEL = os.environ['JIFRAF_MODEL']
    T = os.path.join(KOK, 'tmp'); HF, CKPT, VERI, IDX, RUN, JAXC = MODEL, T + '/q', T + '/veri', T + '/idx', T + '/run', T + '/jaxc'
    KOD = T + '/kod'
CK = os.path.join(RUN, RUN_AD, 'checkpoints')
DURUM = os.path.join(KOK, 'durum')            # uzak durum/ klasörünün yerel kopyası
DURF = os.path.join(KOK if CPU else '/tmp', 'jifraf_dur')

zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE_B64))).extractall(KOD)  # noqa: F821  (defter hücresinde tanımlı)
S = os.path.join(KOD, 'scripts', 'onarim')
EVAL_JSONL = os.environ.get('JIFRAF_EVAL') if CPU and os.environ.get('JIFRAF_EVAL') else os.path.join(KOD, 'tr_alt14.jsonl')
SINAV_JSONL = os.path.join(KOD, 'degerlendirme', 'sinav_tr', 'tum_sorular.jsonl')
sys.path.insert(0, S)
import kayit_esitle  # noqa: E402

SURE = {}


def log(*a):
    print(f'[uzun {(time.time() - T0) / 60:6.1f} dk]', *a, flush=True)


def sureli(ad, f, *a, **k):
    t = time.time()
    try:
        return f(*a, **k)
    finally:
        SURE[ad] = round((time.time() - t) / 60, 2)
        log(f'[süre] {ad} {SURE[ad]} dk')


def kos(cmd, dosya=None, env=None):
    cmd = [str(c) for c in cmd]
    log('$', ' '.join(cmd)[:300])
    f = open(dosya, 'a') if dosya else None
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    son = []
    for line in p.stdout:
        if f:
            f.write(line); f.flush()
        son = (son + [line])[-200:]
        if any(k in line for k in ('Error', 'error:', 'Traceback', '[veri', '[hf2mt', 'TAMAM', '[kayıt]')):
            print(line, end='', flush=True)
    rc = p.wait()
    if f:
        f.close()
    if rc != 0:
        print(''.join(son[-40:]), flush=True)
    return rc


def disk():
    return round(shutil.disk_usage('/tmp').free / 1e9, 1)


# --- 0) sırlar: yalnız ortama konur, hiçbir yere yazılmaz ya da basılmaz
def sirlar():
    if CPU:
        return
    try:
        from kaggle_secrets import UserSecretsClient
        c = UserSecretsClient()
    except Exception as e:  # noqa: BLE001
        log('Kaggle sırları okunamadı:', type(e).__name__); return
    adlar = ['JIFRAF_KAYIT_HEDEF', 'HF_TOKEN', 'JIFRAF_HF_DEPO', 'KAGGLE_USERNAME', 'KAGGLE_KEY', 'JIFRAF_KAGGLE_VERI']
    bulunan = []
    for ad in adlar:
        if os.environ.get(ad):
            continue
        try:
            v = c.get_secret(ad)
        except Exception:  # noqa: BLE001  (sır tanımlı değil)
            v = None
        if v:
            os.environ[ad] = v.strip(); bulunan.append(ad)
    log('sırlar okundu:', ', '.join(bulunan) or 'yok')


sirlar()
HEDEF = kayit_esitle.hedef_ac()
log('kayıt hedefi:', HEDEF.ad)
HEDEF.dene()

# --- 1) uzak durum ve son kayıt
os.makedirs(DURUM, exist_ok=True)
sureli('durum_indir', HEDEF.klasor_indir, 'durum', Path(DURUM))
os.makedirs(DURUM, exist_ok=True)
SON = HEDEF.son()
ILK = SON is None
ONCEKI = sorted(glob.glob(os.path.join(DURUM, 'oturum_*.json')))
OTURUM_NO = len(ONCEKI) + 1
if os.path.exists(os.path.join(DURUM, 'bitti.json')):
    log('eğitim önceki oturumda tamamlanmış:', open(os.path.join(DURUM, 'bitti.json')).read())
log('ilk oturum' if ILK else f"devam: uzak son kayıt {SON['adim']}. adım", f'| oturum {OTURUM_NO} | /tmp boş {disk()} GB')

puan = sorted(glob.glob(os.path.join(GIRDI, '**', 'reap_puanlari.json'), recursive=True))
PUAN = puan[0] if puan else None
assert PUAN or not ILK, 'reap_puanlari.json bulunamadı: girdi veri seti newaff/jifraf-reap-qwen3-sonuc eklenmeli'


# --- 2) hazırlık işleri (aynı anda)
def kurulum():
    if CPU:
        return kos([MTPY, os.path.join(S, 'maxtext_uzun_yama.py'), MT])
    kos([sys.executable, '-m', 'pip', 'install', '-q', 'uv'])
    kos(['git', 'clone', '-q', 'https://github.com/AI-Hypercomputer/maxtext.git', MT])
    kos(['git', '-C', MT, 'checkout', '-q', MT_COMMIT])
    kos([sys.executable, '-m', 'uv', 'venv', '-q', '-p', '3.12', '--seed', MTV])
    kur = [sys.executable, '-m', 'uv', 'pip', 'install', '-q', '--python', MTPY, '-e', MT + '[tpu]',
           'safetensors', 'huggingface_hub', 'datasets', 'transformers', 'ml_dtypes']
    kilit = os.path.join(DURUM, 'mt_kilit.txt')
    # Eğitim süreci ancak ~85 dk hazırlıktan sonra başlıyor: içe aktarma hatası burada, en başta yakalansın.
    dene = [MTPY, '-c', 'import flax.nnx, optax, orbax.checkpoint, grain, qwix; '
                        'import jax; print("içe aktarma tamam", jax.__version__)']
    # İlk oturumda '>=' çözümü uyumsuz flax/jax getirdi (26 Ara: flax nnx 'jax._src.tree_util._registry' ImportError,
    # eğitim 85 dk hazırlıktan sonra düştü). Yedek: AOT'nin doğrulandığı sabit sürüm takımı.
    sabit = '/tmp/mt_sabit.txt'
    open(sabit, 'w').write('\n'.join(['jax==0.12.1', 'jaxlib==0.12.1', 'libtpu==0.0.54', 'flax==0.12.12',
                                      'orbax-checkpoint==0.12.13', 'optax==0.2.9', 'grain==0.2.19',
                                      'qwix==0.1.10', 'chex==0.1.92']) + '\n')
    adaylar = []
    # tpu-requirements '>=' ile yazılı: oturumlar arasında jax/libtpu değişmesin (derleme önbelleği ve sayısal tutarlılık)
    if os.path.exists(kilit) and os.environ.get('JIFRAF_KILIT', '1') == '1':
        adaylar.append(('kilit', ['-c', kilit]))
    adaylar += [('sabit', ['-c', sabit]), ('serbest', [])]
    rc = 1
    for ad, ek in adaylar:
        rc = kos(kur + ek) or kos(dene)
        log(f'[{ad}] kurulum + içe aktarma, rc', rc)
        if rc == 0:
            break
    r = subprocess.run([sys.executable, '-m', 'uv', 'pip', 'freeze', '--python', MTPY], capture_output=True, text=True)
    sat = [l for l in r.stdout.splitlines()
           if l.strip() and not l.startswith('-e') and ' @ ' not in l and not l.lower().startswith('maxtext')]
    if sat and rc == 0:   # yalnız çalıştığı doğrulanan takım kilitlenir
        open(os.path.join(DURUM, 'mt_kilit.txt'), 'w').write('\n'.join(sat) + '\n')
    rc = rc or kos([MTPY, os.path.join(S, 'maxtext_uzun_yama.py'), MT])
    log('maxtext kurulum', rc)
    return rc


def tokenizer():
    if CPU:
        return 0
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL, local_dir=HF, allow_patterns=['*.json', '*.txt'])
    return 0


HAVUZ = ThreadPoolExecutor(6)
IS = {'kurulum': HAVUZ.submit(sureli, 'kurulum', kurulum), 'tok': HAVUZ.submit(sureli, 'tokenizer', tokenizer)}
if not ILK:
    IS['kayit'] = HAVUZ.submit(sureli, 'kayit_indir', kayit_esitle.kayit_al, HEDEF, Path(CK))
IS['veri_indir'] = HAVUZ.submit(sureli, 'veri_indir', HEDEF.klasor_indir, 'veri', Path(VERI))
if os.path.isdir(os.path.join(DURUM, 'jax_cache')) and not os.path.exists(JAXC):
    shutil.copytree(os.path.join(DURUM, 'jax_cache'), JAXC); log('derleme önbelleği yüklendi')
assert IS['tok'].result() == 0
assert IS['kurulum'].result() == 0, 'maxtext kurulumu başarısız'
# Kaggle, hızlandırıcı uzun süre boşta kalınca oturumu "session was idle" (çıkış 137) ile kesiyor: v6 hazırlıkta 85 dk sonra
# öldü (dönüştürme/veri/eval hepsi JAX_PLATFORMS=cpu). Hazırlık boyunca TPU'da küçük bir işlem ve kalp atışı satırı; eğitimden önce durur.
CANLI = None
if not CPU:
    CANLI = subprocess.Popen([MTPY, '-u', '-c', (
        "import time, jax, jax.numpy as jnp\n"
        "x = jnp.ones((2048, 2048), jnp.bfloat16); t0 = time.time(); n = 0\n"
        "while time.time() - t0 < 4 * 3600:\n"
        "    (x @ x).block_until_ready(); n += 1\n"
        "    if n % 10 == 0: print(f'[canlı] TPU kalp atışı {(time.time() - t0) / 60:.0f} dk', flush=True)\n"
        "    time.sleep(30)\n")])
    log('[canlı] hazırlık boyunca TPU kalp atışı başladı')
cpu = dict(os.environ, JAX_PLATFORMS='cpu', HF_XET_CHUNK_CACHE_SIZE_BYTES='0')
NCIP = 1 if CPU else 8
GB = NCIP * PDB * GA                        # küresel toplu (dizi)
EB = NCIP * PDB                             # küresel eval toplu
STEPS = int(TOK_M * 1e6 // (GB * SEQ))
EVAL_INT = max(1, round(EVAL_HER_M * 1e6 / (GB * SEQ)))
KAYIT_INT = max(1, round(KAYIT_HER_M * 1e6 / (GB * SEQ)))
log(f'{STEPS} adım x {GB * SEQ} tok = {STEPS * GB * SEQ / 1e9:.3f}B token | eval her {EVAL_INT} adım | kayıt her {KAYIT_INT} adım')

def donustur():
    # Dönüştürme ~70 dk (60 GB Qwen indirme + 27 dk kayıt). Bir kez yapılır, uzağa 'donusum' olarak konur;
    # sonraki ilk oturumlar (eğitim baştan yeniden başlarsa) doğrudan indirir.
    if os.environ.get('JIFRAF_DONUSUM_INDIR', '1') == '1' and HEDEF.klasor_indir('donusum', Path(CKPT)) \
            and os.path.isdir(os.path.join(CKPT, '0', 'items')):
        log('[donusum] uzaktan indirildi, dönüştürme atlandı'); return 0
    rc = kos([MTPY, '-u', os.path.join(S, 'qwen3moe_hf2mt.py'), '--hf', MODEL, '--indir', HF, '--puanlar', PUAN,
              '--K', K, '--out', CKPT] + (['--dtype', 'float32'] if CPU else ['--sil-parca']),
             os.path.join(KOK, 'log_donustur.txt'), cpu)
    if rc == 0 and not CPU:
        IS['donusum_yukle'] = HAVUZ.submit(sureli, 'donusum_yukle', HEDEF.klasor_yukle, Path(CKPT), 'donusum')
    return rc


if ILK:
    IS['donustur'] = HAVUZ.submit(sureli, 'donustur', donustur)
VERI_YENI = not IS['veri_indir'].result()
if VERI_YENI:   # ilk oturum (ya da uzakta veri yok): hazırla, eğitim başlarken arka planda yükle
    assert ILK or os.environ.get('JIFRAF_VERI_YENIDEN') == '1', \
        'devam oturumunda uzak veri yok: veri yeniden hazırlanırsa sıra değişir (JIFRAF_VERI_YENIDEN=1 ile zorla)'
    IS['veri'] = HAVUZ.submit(sureli, 'veri', kos, [
        MTPY, '-u', os.path.join(S, 'veri_onarim.py'), '--tok', HF, '--eval', EVAL_JSONL, '--ek-yasak', SINAV_JSONL,
        '--out', VERI, '--mtok', round(TOK_M * 1.1, 1), '--tr', 0.8, '--isci', 2 if CPU else min(32, os.cpu_count() or 8)]
        + (['--yerel-tr', os.environ['JIFRAF_YEREL_TR'], '--yerel-en', os.environ['JIFRAF_YEREL_EN'], '--val-belge', 8]
           if CPU else []), os.path.join(KOK, 'log_veri.txt'), cpu)
IS['eval'] = HAVUZ.submit(kos, [MTPY, os.path.join(S, 'eval_tr.py'), '--tok', HF, '--eval', EVAL_JSONL, '--satir', SEQ,
                                '--toplu', EB, '--out', '/tmp/eval_tr.npz' if not CPU else T + '/eval_tr.npz'],
                          os.path.join(KOK, 'log_eval.txt'), cpu)
SINAV_NPZ = '/tmp/sinav_tr.npz' if not CPU else T + '/sinav_tr.npz'
IS['sinav'] = HAVUZ.submit(kos, [MTPY, os.path.join(S, 'sinav_npz.py'), '--tok', HF, '--sorular', SINAV_JSONL,
                                 '--satir', SEQ, '--toplu', EB, '--out', SINAV_NPZ], os.path.join(KOK, 'log_sinav.txt'), cpu)
for k in ('eval', 'sinav', 'veri', 'donustur', 'kayit'):
    if k in IS:
        r = IS[k].result()
        assert r == 0 or (k == 'kayit' and r is not None), f'{k} başarısız ({r})'
if not ILK:
    assert os.path.isdir(os.path.join(CK, str(SON['adim']))), 'kayıt indirilemedi'
VOZ = json.load(open(os.path.join(VERI, 'veri_ozet.json')))
shutil.copy(os.path.join(VERI, 'veri_ozet.json'), KOK)
if VERI_YENI:
    IS['veri_yukle'] = HAVUZ.submit(sureli, 'veri_yukle', HEDEF.klasor_yukle, Path(VERI), 'veri')
SURE['hazirlik'] = round((time.time() - T0) / 60, 2)
log('hazırlık bitti', json.dumps({k: v['tok'] for k, v in VOZ['kaynaklar'].items()}), f'| /tmp boş {disk()} GB')

if CANLI is not None:
    CANLI.terminate()
    try:
        CANLI.wait(60)
    except subprocess.TimeoutExpired:
        CANLI.kill(); CANLI.wait()
    log('[canlı] kalp atışı durdu, TPU eğitime bırakıldı')
    time.sleep(5)
# --- 3) eğitim
TR_W, EN_W = VOZ['kaynaklar']['tr']['tok'], VOZ['kaynaklar'].get('en', {}).get('tok', 0)
train_files = f'{IDX}/tr|{VERI}/tr_train,{TR_W}' + (f';{IDX}/en|{VERI}/en_train,{EN_W}' if EN_W else '')
eval_files = f'{IDX}/v_tr|{VERI}/tr_val'
OPTA = {'muon': ['opt_type=muon', 'muon_type=maxtext_muon', 'muon_use_all_to_all=true', 'muon_consistent_rms=0.2',
                 'muon_weight_decay=0.1', 'adam_b1=0.9', 'adam_b2=0.95', 'adam_weight_decay=0.0'],
        'adamw': ['opt_type=adamw', 'adam_b1=0.9', 'adam_b2=0.95', 'adam_weight_decay=0.1']}[OPT]
ORTAK = ['model_name=qwen3-30b-a3b-base', 'override_model_config=True', f'num_experts={K}', 'logits_via_embedding=false',
         'megablox=true', 'sparse_matmul=true', 'capacity_factor=-1.0', 'load_balance_loss_weight=0.001',
         'weight_dtype=bfloat16', 'grad_dtype=bfloat16', 'mu_dtype=bfloat16', 'param_update_stochastic_rounding=true',
         *OPTA, 'ici_fsdp_parallelism=8', 'remat_policy=full', 'num_vocab_tiling=4', 'scan_layers=true',
         f'max_target_length={SEQ}', 'dtype=bfloat16', f'eval_per_device_batch_size={PDB}',
         f'base_output_directory={RUN}', f'run_name={RUN_AD}', f'steps={STEPS}', f'learning_rate_schedule_steps={STEPS}',
         f'learning_rate={LR}', 'lr_schedule_type=wsd', f'warmup_steps_fraction={ISINMA}', 'wsd_decay_steps_fraction=0.1',
         'learning_rate_final_fraction=0.1', 'dataset_type=grain', 'grain_file_type=mmap_npy',
         f'grain_train_files={train_files}', f'grain_eval_files={eval_files}', f"mmap_eod_id={VOZ['eod']}",
         'reset_attention_mask=false', 'eod_mask_loss=false', 'grain_worker_count=1', 'tokenizer_type=huggingface',
         f'tokenizer_path={HF}', f'eval_interval={EVAL_INT}', 'eval_steps=1', 'enable_checkpointing=true',
         f'checkpoint_period={KAYIT_INT}', f'max_num_checkpoints_to_keep={YEREL_KAYIT}', 'async_checkpointing=true',
         'save_checkpoint_on_completion=true', 'save_checkpoint_on_start=false', 'data_shuffle_seed=1', 'enable_tensorboard=false', 'log_period=10',
         'skip_jax_distributed_system=True', f'jax_cache_dir={JAXC}', f'blend_cache_dir={IDX}/karisim']
if CPU:   # küçük model, CPU (test_uzun_cpu.py)
    ORTAK = [x for x in ORTAK if not x.startswith(('megablox', 'ici_fsdp', 'num_vocab_tiling', 'weight_dtype', 'grad_dtype',
                                                   'param_update', 'dtype', 'num_experts=', 'max_target_length',
                                                   'jax_cache_dir', 'muon_use_all_to_all', 'log_period'))]
    ORTAK += ['base_emb_dim=64', 'base_mlp_dim=32', 'base_moe_mlp_dim=32', 'base_num_query_heads=4', 'base_num_kv_heads=2',
              'base_num_decoder_layers=2', 'head_dim=16', f'num_experts={K}', 'num_experts_per_tok=2', 'megablox=false',
              'attention=dot_product', 'weight_dtype=float32', 'dtype=float32', f'max_target_length={SEQ}',
              'num_vocab_tiling=2', 'hardware=cpu', 'log_period=1']

KAYIP_PAY_DK = float(os.environ.get('JIFRAF_KAYIT_PAY_DK', 12))     # dur dosyasından süreç çıkışına (adım + yerel son kayıt)
on_yuk = [json.load(open(p)).get('yukleme_dk_azami') for p in ONCEKI]
on_yuk = [x for x in on_yuk if x]
YUKLEME_DK = [float(os.environ.get('JIFRAF_YUKLEME_DK', max(on_yuk) * 1.3 if on_yuk else 35))]
YUKLEYICI = kayit_esitle.ArkaYukleyici(HEDEF, Path(CK), baslangic=None if ILK else SON['adim'])
YUKLEYICI.start()


DUR_ADIM = int(os.environ.get('JIFRAF_DUR_ADIM', 0)) if CPU else 0   # test_uzun_cpu.py: bu adımdan sonra temiz dur


def dur_ani():
    """Dur dosyası anı: son yükleme ve yerel kayıt için pay bırakılır; oturum içinde ölçülen yükleme süresiyle güncellenir."""
    if YUKLEYICI.sureler:
        YUKLEME_DK[0] = max(YUKLEME_DK[0], max(YUKLEYICI.sureler) * 1.3)
    return T0 + (BITIS_DK - YUKLEME_DK[0] - KAYIP_PAY_DK - 5) * 60


def egit(pdb, ga, ilk):
    args = [MTPY, '-u', '-m', 'maxtext.trainers.pre_train.train', os.path.join(MT, 'src/maxtext/configs/base.yml'),
            *ORTAK, f'per_device_batch_size={pdb}', f'gradient_accumulation_steps={ga}']
    if ilk:
        args.append(f'load_parameters_path={CKPT}/0/items')
    if os.path.exists(DURF):
        os.remove(DURF)
    env = dict(os.environ, JIFRAF_DUR=DURF, JIFRAF_EVAL_NPZ='/tmp/eval_tr.npz' if not CPU else T + '/eval_tr.npz',
               JIFRAF_EVAL_JSONL=os.path.join(KOK, 'tr_bpb.jsonl'), JIFRAF_SINAV_NPZ=SINAV_NPZ,
               JIFRAF_SINAV_JSONL=os.path.join(KOK, 'sinav_tr.jsonl'), PYTHONUNBUFFERED='1')
    for a in ('HF_TOKEN', 'KAGGLE_KEY', 'KAGGLE_USERNAME'):   # eğitim sürecinin bunlara ihtiyacı yok
        env.pop(a, None)
    if CPU:
        env['JAX_PLATFORMS'] = 'cpu'
    log(f'[egit] pdb {pdb} ga {ga} | {"ilk: dönüştürülmüş ağırlıktan" if ilk else "son kayıttan devam"} | /tmp boş {disk()} GB')
    t_bas = time.time()
    dosya = open(os.path.join(KOK, f'log_egit_{OTURUM_NO}.txt'), 'a')
    p = subprocess.Popen(args, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                         start_new_session=True)
    d = {'pdb': pdb, 'ga': ga, 'adim': [], 'oom': False, 'durdu': None, 'ema': None, 'son20': []}
    t_dur = [None]

    def bekci():
        while p.poll() is None:
            if time.time() > dur_ani() and t_dur[0] is None:
                open(DURF, 'w').close(); t_dur[0] = time.time(); d['durdu'] = d['durdu'] or 'sure'
                log(f'[bekçi] süre: dur dosyası bırakıldı (yükleme payı {YUKLEME_DK[0]:.0f} dk)')
            if t_dur[0] and time.time() > t_dur[0] + (KAYIP_PAY_DK + 8) * 60:
                d['durdu'] = 'sure_zorla'; log('[bekçi] temiz çıkış gecikti, zorla durduruluyor')
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                return
            time.sleep(5)
    threading.Thread(target=bekci, daemon=True).start()
    for line in p.stdout:
        dosya.write(line)
        m = re.search(r'completed step: (\d+), seconds: ([\d.]+), TFLOP/s/device: ([\d.]+), Tokens/s/device: ([\d.]+).*?loss: ([\d.]+)', line)
        if m:
            s, sec, tf, tps, loss = int(m[1]), float(m[2]), float(m[3]), float(m[4]), float(m[5])
            d['adim'].append([s, loss, sec])
            if len(d['adim']) == 1:
                d['ilk_adim_dk'] = round((time.time() - t_bas) / 60, 2)
                log(f'[bekçi] ilk adım {s}: kayıp {loss:.3f}, başlangıçtan {d["ilk_adim_dk"]} dk')
                if ilk and not CPU and os.path.isdir(CKPT):   # ağırlıklar yüklendi; dönüştürülmüş kopyaya gerek yok
                    def sil():   # önce uzağa yükleme bitsin
                        if 'donusum_yukle' in IS:
                            try:
                                IS['donusum_yukle'].result()
                            except Exception as e:  # noqa: BLE001
                                log('[donusum] yükleme hatası', e)
                        shutil.rmtree(CKPT, True)
                    threading.Thread(target=sil, daemon=True).start()
            if DUR_ADIM and s >= DUR_ADIM and t_dur[0] is None:   # yalnız deneme: süre dolmuş gibi dur
                open(DURF, 'w').close(); t_dur[0] = time.time(); d['durdu'] = 'deneme'
                log(f'[bekçi] deneme: {s}. adımda dur dosyası bırakıldı')
            d['son20'] = (d['son20'] + [loss])[-20:]
            d['ema'] = loss if d['ema'] is None else d['ema'] + (loss - d['ema']) / 200
            if len(d['adim']) > 300 and sum(d['son20']) / 20 > d['ema'] + float(os.environ.get('JIFRAF_SICRAMA', 0.25)):
                log(f'[bekçi] kayıp sıçraması: son20 {sum(d["son20"]) / 20:.3f} > ema {d["ema"]:.3f} (adım {s})')
                d['durdu'] = 'sicrama'; os.killpg(p.pid, signal.SIGKILL); break
            if s % 50 == 0 or len(d['adim']) < 3:
                log(f'[adım {s}/{STEPS}] kayıp {loss:.4f} | {sec:.2f} sn | {tps * NCIP:.0f} tok/s | {tf:.1f} TFLOP/s/çip')
        if 'JIFRAF' in line or 'RESOURCE_EXHAUSTED' in line or 'Traceback' in line or 'Saved a checkpoint' in line \
                or 'Restoring' in line or 'restor' in line.lower() and 'checkpoint' in line.lower():
            print(line, end='', flush=True)
            if 'RESOURCE_EXHAUSTED' in line:
                d['oom'] = True
    rc = p.wait()
    dosya.close()
    d['rc'], d['egit_dk'] = rc, round((time.time() - t_bas) / 60, 2)
    if t_dur[0]:
        d['cikis_dk'] = round((time.time() - t_dur[0]) / 60, 2)
    if d['adim']:
        sn = sorted(x[2] for x in d['adim'][5:]) or [d['adim'][-1][2]]
        d['sn_adim_medyan'] = sn[len(sn) // 2]
        d['tok_sn'] = round(pdb * ga * NCIP * SEQ / d['sn_adim_medyan'])
        d['adim_ilk_son'] = [d['adim'][0][0], d['adim'][-1][0]]
    d.pop('son20', None)
    d['adim'] = d['adim'][-5:]
    return d


SONUC = []
ilk = ILK
# AOT (raporlar/onarim_uzun_aot.json): Muon pdb4 14,75 GiB ile sığıyor, pdb2+ga2 16,2 GiB ile sığmıyor (biriktirme tamponu).
# Bu yüzden yarı toplu yedeği yalnız JIFRAF_YEDEK=1 ile denenir; varsayılan: bellek yetmezse oturum temiz durur.
YEDEK = os.environ.get('JIFRAF_YEDEK', '0') == '1' and PDB > 1
for pdb, ga in ([(PDB, GA), (PDB // 2, GA * 2)] if YEDEK else [(PDB, GA)]):
    if time.time() > dur_ani() - 30 * 60:
        log('[bekçi] eğitime yetecek süre kalmadı'); break
    d = egit(pdb, ga, ilk)
    SONUC.append(d)
    if d['adim']:
        ilk = ilk and not kayit_esitle.tamam_kayitlar(Path(CK))
    if d['durdu'] == 'sicrama' and time.time() < dur_ani() - 30 * 60:
        log('[bekçi] sıçrama sonrası son kayıttan bir kez yeniden')
        d = egit(pdb, ga, ilk and not kayit_esitle.tamam_kayitlar(Path(CK))); SONUC.append(d)
    if d['oom'] and not d['adim']:
        if YEDEK and ga == GA:
            log('[bekçi] bellek yetmedi, pdb yarıya, gradyan biriktirme ikiye (küresel toplu aynı)'); continue
        log('[bekçi] bellek yetmedi; son kayıt yerinde, ayarları raporla birlikte gözden geçir')
    break

# --- 4) durum, son kayıt yükleme
def durum_yaz():
    """Oturum özeti + birikmiş ölçümler + derleme önbelleği DURUM'a. İki kez çağrılabilir (ölçümler bir kez eklenir)."""
    son = HEDEF.son() or {}
    tamam = kayit_esitle.tamam_kayitlar(Path(CK))
    oz = {'oturum': OTURUM_NO, 'ilk': ILK, 'hedef': HEDEF.ad, 'sure_dk': round((time.time() - T0) / 60, 1),
          'asama_dk': SURE, 'uzak_son_adim': son.get('adim'), 'yerel_son_adim': tamam[-1] if tamam else None,
          'adim_hedef': STEPS, 'yukleme_dk': [round(x, 1) for x in YUKLEYICI.sureler],
          'yukleme_dk_azami': round(max(YUKLEYICI.sureler), 1) if YUKLEYICI.sureler else None,
          'yukleme_hata': YUKLEYICI.hatalar, 'egitim': SONUC, 'opt': OPT, 'lr': LR}
    if tamam and tamam[-1] + 1 >= STEPS and son.get('adim') == tamam[-1]:
        json.dump({'adim': tamam[-1], 'oturum': OTURUM_NO}, open(os.path.join(DURUM, 'bitti.json'), 'w'))
    json.dump(oz, open(os.path.join(DURUM, f'oturum_{OTURUM_NO:02d}.json'), 'w'), indent=1, ensure_ascii=False)
    for f in ('tr_bpb.jsonl', 'sinav_tr.jsonl'):   # ölçümler oturumlar boyunca birikir
        if os.path.exists(os.path.join(KOK, f)):
            with open(os.path.join(DURUM, f), 'a') as g:
                g.write(open(os.path.join(KOK, f)).read())
            os.remove(os.path.join(KOK, f))
    if os.path.isdir(JAXC) and kayit_esitle.boyut(JAXC) < 2e9 and not os.path.isdir(os.path.join(DURUM, 'jax_cache')):
        shutil.copytree(JAXC, os.path.join(DURUM, 'jax_cache'))
    return oz, son


log('eğitim bitti; yerel kayıtlar', kayit_esitle.tamam_kayitlar(Path(CK)))
durum_yaz()
if HEDEF.ad == 'kaggle':   # Kaggle'da her sürüm her şeyi içerir: durum, son kayıtla aynı sürümde gitsin
    HEDEF.klasor_yukle(Path(DURUM), 'durum')
sureli('son_yukleme', YUKLEYICI.bitir, T0 + (BITIS_DK - 4) * 60)
for _ad in ('veri_yukle', 'donusum_yukle'):
    if _ad in IS:
        try:
            IS[_ad].result(timeout=max(1, T0 + (BITIS_DK - 3) * 60 - time.time()))
        except Exception as e:  # noqa: BLE001
            log(f'{_ad} tamamlanamadı:', type(e).__name__, str(e)[:200])
oz, son = durum_yaz()
if HEDEF.ad != 'kaggle':
    try:
        HEDEF.klasor_yukle(Path(DURUM), 'durum')
    except Exception as e:  # noqa: BLE001
        log('durum yüklenemedi:', type(e).__name__, str(e)[:200])

# --- 5) özet: ölçüm tablosu (tüm oturumlar) ve kalan iş
bpb = [json.loads(l) for l in open(os.path.join(DURUM, 'tr_bpb.jsonl'))] if os.path.exists(os.path.join(DURUM, 'tr_bpb.jsonl')) else []
snv = {r['adim']: r for r in (json.loads(l) for l in open(os.path.join(DURUM, 'sinav_tr.jsonl')))} \
    if os.path.exists(os.path.join(DURUM, 'sinav_tr.jsonl')) else {}
sat = ['# Uzun onarım (Kaggle TPU v5e-8)', '',
       f'Model {MODEL}, {K} uzman/katman (REAP), {OPT}, lr {LR}. Hedef {STEPS} adım ({STEPS * GB * SEQ / 1e9:.2f}B token).', '',
       '| Adım | Token (M) | TR bpb | sinav_tr acc | acc_bayt |', '|---|---|---|---|---|']
for r in bpb:
    s = snv.get(r['adim'], {})
    sat.append(f"| {r['adim']} | {r['token'] / 1e6:.0f} | {r['bpb']:.4f} | {s.get('acc', '-')} | {s.get('acc_bayt', '-')} |")
hiz = [x.get('tok_sn') for x in SONUC if x.get('tok_sn')]
kalan = STEPS - (son.get('adim') or 0) - 1
sat += ['', f"Bu oturum: {json.dumps({k: oz[k] for k in ('uzak_son_adim', 'yukleme_dk', 'sure_dk')}, ensure_ascii=False)}",
        f'Kalan adım: {max(0, kalan)}' + (f' (~{kalan * GB * SEQ / hiz[-1] / 3600:.1f} sa eğitim)' if hiz and kalan > 0 else '')]
open(os.path.join(KOK, 'ozet.md'), 'w').write('\n'.join(sat) + '\n')
print('\n'.join(sat), flush=True)
log('bitti')
