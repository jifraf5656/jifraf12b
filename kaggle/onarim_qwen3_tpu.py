# Onarım ölçümü: REAP ile 48 uzmana budanmış Qwen3-30B-A3B-Base'i Kaggle TPU v5e-8'de kısa süre eğit, TR bpb eğrisini ölç.
# Kaggle: Accelerator TPU v5e-8, Internet On, girdi veri seti: newaff/jifraf-reap-qwen3-sonuc (reap_puanlari.json).
# Bu çekirdek TPU'ya dokunmaz; TPU yalnız sırayla çalışan MaxText alt süreçlerinde açılır.
#
# Koşular (sırayla, süre yettiğince):
#   A  tüm parametreler, AdamW, lr 2e-5, ~50M token (TR %80 / EN %20), pdb 4 (65.536 tok/adım)
#   B  yalnız yönlendirici + uzmanlar (trainable_parameters_mask=['.*moe_block.*']), A ile aynı veri ve ayarlar
# Her ~2,5M tokende TR bpb (reap_qwen3.py ile aynı ölçü, aynı 249 belge). Adım 1 ölçümü lr=0'da (ısınma başı), yani
# budanmış başlangıç modelidir ve REAP sonucundaki 1,063 ile aynı çıkmalıdır.
# Çıktı: /kaggle/working/onarim/{A,B}_tr_bpb.jsonl, egri.json, egri.png, ozet.md, log_*.txt
import base64, glob, io, json, os, shutil, subprocess, sys, threading, time, zipfile
from concurrent.futures import ThreadPoolExecutor

T0 = time.time()
KOK = os.environ.get('JIFRAF_KOK', '/kaggle/working/onarim'); os.makedirs(KOK, exist_ok=True)
GIRDI = os.environ.get('JIFRAF_GIRDI', '/kaggle/input')
BITIS_DK = float(os.environ.get('JIFRAF_BITIS_DK', 8 * 60 + 30))      # Kaggle TPU oturumu 9 sa
BITIS = T0 + BITIS_DK * 60
MODEL = os.environ.get('JIFRAF_MODEL', 'Qwen/Qwen3-30B-A3B-Base')
K = int(os.environ.get('JIFRAF_K', 48))
TOK_M = float(os.environ.get('JIFRAF_TOK_M', 50))                    # koşu başına eğitim tokenı (milyon)
PDB = int(os.environ.get('JIFRAF_PDB', 4))
SEQ = int(os.environ.get('JIFRAF_SEQ', 2048))
LR = os.environ.get('JIFRAF_LR', '2e-5')
KOSULAR = os.environ.get('JIFRAF_KOSULAR', 'A,B').split(',')
EVAL_HER_M = float(os.environ.get('JIFRAF_EVAL_HER_M', 2.5))         # kaç milyon tokende bir TR bpb
MT_COMMIT = 'a652251'   # 15-16 Ara AOT ve CPU uçtan uca denetiminde kullanılan MaxText
MT, MTV = '/tmp/maxtext', '/tmp/mt_env'; MTPY = os.path.join(MTV, 'bin', 'python')
KOD = '/tmp/onarim_kod'
HF = '/tmp/qwen_hf'; CKPT = '/tmp/q48'; VERI = '/tmp/veri'; IDX = '/tmp/idx'
# CPU denemesi (koşucunun kendisini sınamak için): kurulu MaxText, yerel küçük HF modeli, yerel jsonl veri, 1 cihaz.
CPU = os.environ.get('JIFRAF_CPU_DENEME') == '1'
if CPU:
    MT, MTV = os.environ['JIFRAF_MT'], os.environ['JIFRAF_MTV']; MTPY = os.path.join(MTV, 'bin', 'python')
    MODEL = os.environ['JIFRAF_MODEL']                          # yerel HF dizini (test_onarim_cpu.py çıktısı)
    T = os.path.join(KOK, 'tmp'); HF, CKPT, VERI, IDX = MODEL, T + '/q', T + '/veri', T + '/idx'
    KOD = T + '/kod'

zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE_B64))).extractall(KOD)  # noqa: F821  (defter hücresinde tanımlı)
EVAL_JSONL = os.path.join(KOD, 'tr_alt14.jsonl')
if CPU and os.environ.get('JIFRAF_EVAL'):
    EVAL_JSONL = os.environ['JIFRAF_EVAL']
S = os.path.join(KOD, 'scripts', 'onarim')


def log(*a):
    print(f'[onarim {(time.time() - T0) / 60:6.1f} dk]', *a, flush=True)


def kos(cmd, dosya=None, env=None, zaman=None):
    cmd = [str(c) for c in cmd]
    log('$', ' '.join(cmd)[:400])
    f = open(dosya, 'a') if dosya else None
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    son = []
    for line in p.stdout:
        if f:
            f.write(line); f.flush()
        if 'Config param' not in line:
            son = (son + [line])[-200:]
            if any(k in line for k in ('JIFRAF', 'completed step', 'Error', 'error', 'Traceback', '[veri', '[hf2mt', 'TAMAM')):
                print(line, end='', flush=True)
        if zaman and time.time() > zaman:
            p.kill(); log('süre doldu, süreç durduruldu'); break
    rc = p.wait()
    if f:
        f.close()
    if rc != 0:
        print(''.join(son[-40:]), flush=True)
    return rc


# 1) kurulum, model indirme+dönüştürme, veri, ölçüm seti: aynı anda
def kurulum():
    if CPU:
        return kos([MTPY, os.path.join(S, 'maxtext_eval_yama.py'), MT])
    kos([sys.executable, '-m', 'pip', 'install', '-q', 'uv'])
    kos(['git', 'clone', '-q', 'https://github.com/AI-Hypercomputer/maxtext.git', MT])
    kos(['git', '-C', MT, 'checkout', '-q', MT_COMMIT])
    kos([sys.executable, '-m', 'uv', 'venv', '-q', '-p', '3.12', '--seed', MTV])
    rc = kos([sys.executable, '-m', 'uv', 'pip', 'install', '-q', '--python', MTPY, '-e', MT + '[tpu]',
              'safetensors', 'huggingface_hub', 'datasets', 'transformers', 'ml_dtypes', 'matplotlib'])
    rc = rc or kos([MTPY, os.path.join(S, 'maxtext_eval_yama.py'), MT])
    log('maxtext kurulum', rc)
    return rc


def tokenizer():
    if CPU:
        return 0
    # Kurulum bitmeden çekirdek python'u ile: yalnız yapılandırma + tokenizer dosyaları
    kos([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'huggingface_hub'])
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL, local_dir=HF, allow_patterns=['*.json', '*.txt'])
    return 0


puan = sorted(glob.glob(os.path.join(GIRDI, '**', 'reap_puanlari.json'), recursive=True))
assert puan, 'reap_puanlari.json bulunamadı: girdi veri seti newaff/jifraf-reap-qwen3-sonuc eklenmeli'
PUAN = puan[0]
reap_oz = glob.glob(os.path.join(os.path.dirname(PUAN), 'ozet.json'))
REAP_BPB = json.load(open(reap_oz[0]))['sonuc'][str(K)]['bpb'] if reap_oz else None
log('REAP puanları', PUAN, '| REAP ölçümünde', K, 'uzman TR bpb', REAP_BPB)

HAVUZ = ThreadPoolExecutor(4)
IS = {'kurulum': HAVUZ.submit(kurulum), 'tok': HAVUZ.submit(tokenizer)}
assert IS['tok'].result() == 0
assert IS['kurulum'].result() == 0, 'maxtext kurulumu başarısız'
cpu = dict(os.environ, JAX_PLATFORMS='cpu', HF_XET_CHUNK_CACHE_SIZE_BYTES='0', TOKENIZERS_PARALLELISM='true')
NCIP = 1 if CPU else 8
EB = NCIP * PDB
IS['donustur'] = HAVUZ.submit(kos, [MTPY, '-u', os.path.join(S, 'qwen3moe_hf2mt.py'), '--hf', MODEL, '--indir', HF,
                                    '--puanlar', PUAN, '--K', K, '--out', CKPT] + ([] if CPU else ['--sil-parca']),
                              os.path.join(KOK, 'log_donustur.txt'), cpu)
IS['veri'] = HAVUZ.submit(kos, [MTPY, '-u', os.path.join(S, 'veri_onarim.py'), '--tok', HF, '--eval', EVAL_JSONL,
                                '--out', VERI, '--mtok', TOK_M * 1.1, '--tr', 0.8]
                          + (['--yerel-tr', os.environ['JIFRAF_YEREL_TR'], '--yerel-en', os.environ['JIFRAF_YEREL_EN'],
                              '--val-belge', 8] if CPU else []), os.path.join(KOK, 'log_veri.txt'), cpu)
IS['eval'] = HAVUZ.submit(kos, [MTPY, os.path.join(S, 'eval_tr.py'), '--tok', HF, '--eval', EVAL_JSONL, '--satir', SEQ,
                                '--toplu', EB, '--out', '/tmp/eval_tr.npz'], os.path.join(KOK, 'log_eval.txt'), cpu)
for k in ('eval', 'veri', 'donustur'):
    assert IS[k].result() == 0, f'{k} başarısız'
shutil.copy(os.path.join(VERI, 'veri_ozet.json'), KOK)
VOZ = json.load(open(os.path.join(VERI, 'veri_ozet.json')))
log('hazırlık bitti', json.dumps({k: v['tok'] for k, v in VOZ['kaynaklar'].items()}))

# 2) eğitim koşuları
STEPS = int(TOK_M * 1e6 // (EB * SEQ))
EVAL_INT = max(1, int(EVAL_HER_M * 1e6 // (EB * SEQ)))
TR_W, EN_W = VOZ['kaynaklar']['tr']['tok'], VOZ['kaynaklar'].get('en', {}).get('tok', 0)
train_files = f'{IDX}/tr|{VERI}/tr_train,{TR_W}' + (f';{IDX}/en|{VERI}/en_train,{EN_W}' if EN_W else '')
eval_files = f'{IDX}/v_tr|{VERI}/tr_val'
ORTAK = ['model_name=qwen3-30b-a3b-base', 'override_model_config=True', f'num_experts={K}', 'logits_via_embedding=false',
         'megablox=true', 'sparse_matmul=true', 'capacity_factor=-1.0', 'load_balance_loss_weight=0.001',
         'weight_dtype=bfloat16', 'grad_dtype=bfloat16', 'mu_dtype=bfloat16', 'param_update_stochastic_rounding=true',
         'opt_type=adamw', 'adam_b1=0.9', 'adam_b2=0.95', 'adam_weight_decay=0.1', 'ici_fsdp_parallelism=8',
         'remat_policy=full', 'num_vocab_tiling=4', 'scan_layers=true', f'max_target_length={SEQ}', 'dtype=bfloat16',
         f'per_device_batch_size={PDB}', f'eval_per_device_batch_size={PDB}',
         f'load_parameters_path={CKPT}/0/items', 'base_output_directory=/tmp/run', f'steps={STEPS}',
         f'learning_rate_schedule_steps={STEPS}', f'learning_rate={LR}', 'lr_schedule_type=wsd',
         'warmup_steps_fraction=0.02', 'wsd_decay_steps_fraction=0.1', 'learning_rate_final_fraction=0.1',
         'dataset_type=grain', 'grain_file_type=mmap_npy', f'grain_train_files={train_files}',
         f'grain_eval_files={eval_files}', f"mmap_eod_id={VOZ['eod']}", 'reset_attention_mask=false',
         'eod_mask_loss=false', 'grain_worker_count=1', 'tokenizer_type=huggingface', f'tokenizer_path={HF}',
         f'eval_interval={EVAL_INT}', 'eval_steps=1', 'enable_checkpointing=false', 'data_shuffle_seed=1',
         'enable_tensorboard=false', 'log_period=10', 'skip_jax_distributed_system=True', 'jax_cache_dir=/tmp/jax_cache']
if CPU:   # küçük model, CPU
    ORTAK = [x for x in ORTAK if not x.startswith(('megablox', 'ici_fsdp', 'num_vocab_tiling', 'weight_dtype', 'grad_dtype',
                                                   'param_update', 'dtype', 'num_experts=', 'max_target_length',
                                                   'jax_cache_dir'))]
    ORTAK += ['base_emb_dim=64', 'base_mlp_dim=32', 'base_moe_mlp_dim=32', 'base_num_query_heads=4', 'base_num_kv_heads=2',
              'base_num_decoder_layers=2', 'head_dim=16', f'num_experts={K}', 'num_experts_per_tok=2', 'megablox=false',
              'attention=dot_product', 'weight_dtype=float32', 'dtype=float32', f'max_target_length={SEQ}']
EK = {'A': [], 'B': ["trainable_parameters_mask=['.*moe_block.*']"]}
SABIT_BITIS_M = STEPS * 0.9 * EB * SEQ / 1e6
sonuclar = {}
for ad in KOSULAR:
    kalan = BITIS - time.time()
    if kalan < 40 * 60:
        log(f'koşu {ad} atlandı: kalan süre {kalan / 60:.0f} dk'); continue
    jl = os.path.join(KOK, f'{ad}_tr_bpb.jsonl')
    env = dict(os.environ, JIFRAF_EVAL_NPZ='/tmp/eval_tr.npz', JIFRAF_EVAL_JSONL=jl, PYTHONUNBUFFERED='1')
    t = time.time()
    rc = kos([MTPY, '-u', '-m', 'maxtext.trainers.pre_train.train', os.path.join(MT, 'src/maxtext/configs/base.yml'),
              *ORTAK, *EK[ad], f'run_name=onarim_{ad}'], os.path.join(KOK, f'log_{ad}.txt'), env, BITIS - 10 * 60)
    sat = [json.loads(l) for l in open(jl)] if os.path.exists(jl) else []
    sonuclar[ad] = {'rc': rc, 'sure_dk': round((time.time() - t) / 60, 1), 'olcum': len(sat)}
    if sat:
        sonuclar[ad].update(ilk_bpb=sat[0]['bpb'], son_bpb=sat[-1]['bpb'], son_mtok=sat[-1]['token'] / 1e6)
    # gerçek hız: log'daki adım sürelerinden (ilk 5 adım derleme/ısınma, atılır)
    sn = []
    for l in open(os.path.join(KOK, f'log_{ad}.txt')):
        if 'completed step:' in l and 'seconds:' in l:
            try:
                sn.append(float(l.split('seconds:')[1].split(',')[0]))
            except ValueError:
                pass
    if len(sn) > 8:
        import statistics
        m = statistics.median(sn[5:])
        sonuclar[ad].update(sn_adim_medyan=round(m, 3), tok_sn=round(EB * SEQ / m))
    log('koşu', ad, json.dumps(sonuclar[ad]))
    json.dump(sonuclar, open(os.path.join(KOK, 'kosular.json'), 'w'), indent=1)

# 3) eğri ve tahmin
jls = [os.path.join(KOK, f'{a}_tr_bpb.jsonl') for a in KOSULAR if os.path.exists(os.path.join(KOK, f'{a}_tr_bpb.jsonl'))]
if jls:
    cmd = [MTPY, os.path.join(S, 'egri_tahmin.py'), '--hedef', '0.80', '--sabit-bitis', round(SABIT_BITIS_M, 2),
           '--out', os.path.join(KOK, 'egri.json'), '--cizim', os.path.join(KOK, 'egri.png')]
    for j in jls:
        cmd += ['--jsonl', j, '--etiket', os.path.basename(j).split('_')[0]]
    kos(cmd, os.path.join(KOK, 'log_egri.txt'))
    eg = json.load(open(os.path.join(KOK, 'egri.json'))) if os.path.exists(os.path.join(KOK, 'egri.json')) else {}
    sat = ['# Onarım ölçümü (Kaggle TPU v5e-8)', '',
           f'Model {MODEL}, {K} uzman/katman (REAP). REAP ölçümünde başlangıç TR bpb: {REAP_BPB}. Hedef 0,80.', '',
           '| Koşu | Adım 1 bpb | Son bpb | Görülen token | 0,80 için tahmin (M token) | Aralık | tok/sn | 0,80 için v5e-8 saati | Kaggle haftası (20 sa) |',
           '|---|---|---|---|---|---|---|---|---|']

    def _m(v):
        return '-' if v is None else ('∞' if v == float('inf') else f'{v:.0f}')
    for a in sonuclar:
        e = eg.get(a, {}).get('ozet', {})
        s = sonuclar[a]
        m, ts = e.get('merkez_mtok'), s.get('tok_sn')
        sa = (m * 1e6 / ts / 3600) if (m is not None and ts and m != float('inf')) else None
        sat.append(f"| {a} | {s.get('ilk_bpb', 0):.4f} | {s.get('son_bpb', 0):.4f} | {s.get('son_mtok', 0):.1f}M | "
                   f"{_m(m)} | {_m(e.get('alt_mtok'))}-{_m(e.get('ust_mtok'))} | {ts} | "
                   f"{'-' if sa is None else f'{sa:.1f}'} | {'-' if sa is None else f'{sa / 20:.2f}'} |")
    sat += ['', 'Gözlenen 0,80 geçişi (varsa): ' + ', '.join(f"{a}: {eg.get(a, {}).get('gozlenen_hedef_mtok')}" for a in sonuclar)]
    open(os.path.join(KOK, 'ozet.md'), 'w').write('\n'.join(sat) + '\n')
    print('\n'.join(sat), flush=True)
log('bitti')
