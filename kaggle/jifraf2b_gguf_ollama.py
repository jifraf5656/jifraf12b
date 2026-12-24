# JIFRAF-2B sohbet modeli -> Ollama'da açılan standart GGUF (Kaggle CPU, internet AÇIK).
# Girdiler (Add Input): SFT çıktı veri seti (sft_hf, v3'te sft_hf_e1 de; ör. newaff/jifraf2b-sft-v3-cikti), isteğe bağlı newaff/jifraf2b-sft-tr-veri (sohbet_tr.jsonl).
# Çıktı: /kaggle/working/gguf_cikti/  (jifraf2b-Q8_0.gguf, jifraf2b-Q4_K_M.gguf, Modelfile, ozet.json ve ölçümler)
# Akış: llama.cpp derle -> logit bias'ı lm_head'e katla -> GGUF (unigram "t5" sözlük) -> sözlük birebirlik sınaması
#       -> nicemleme -> PyTorch / llama.cpp perplexity karşılaştırması -> Modelfile.
import os, sys, subprocess, json, glob, time, shutil

T0 = time.time()
KOK = os.environ.get('JIFRAF_KOK', '/kaggle/working')
GIRDI = os.environ.get('JIFRAF_GIRDI', '/kaggle/input')
GECICI = os.environ.get('JIFRAF_GECICI', '/tmp/gguf_is')
DAL = os.environ.get('JIFRAF_DAL', 'gguf-ollama')
LLAMA_SHA = os.environ.get('JIFRAF_LLAMA_SHA', '20ec61b')  # 22 Ara 2026 ana dal; prova bu sürümle geçti
CIKTI = os.path.join(KOK, 'gguf_cikti')
os.makedirs(CIKTI, exist_ok=True); os.makedirs(GECICI, exist_ok=True)


def kos(cmd, **kw):
    print('$', cmd if isinstance(cmd, str) else ' '.join(cmd), flush=True)
    p = subprocess.Popen(cmd, shell=isinstance(cmd, str), text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **kw)
    cikti = []
    for satir in p.stdout:  # akıt (24 Ara dersi: capture_output ilerlemeyi gizliyordu)
        cikti.append(satir)
        if len(cikti) < 400 or not satir.startswith(('llama_', 'load', 'print_info')):
            print(satir, end='', flush=True)
    if p.wait():
        raise SystemExit(f'komut başarısız ({p.returncode})')
    return ''.join(cikti)


def bul(desen):
    return sorted(glob.glob(os.path.join(GIRDI, '**', desen), recursive=True))


# 1) kod + llama.cpp
DEPO = os.path.join(GECICI, 'jifraf12b')
if not os.path.isdir(DEPO):
    kos(['git', 'clone', '--depth', '1', '-b', DAL, 'https://github.com/jifraf5656/jifraf12b', DEPO])
KOMMIT = kos(['git', '-C', DEPO, 'rev-parse', '--short', 'HEAD']).strip()
LC = os.path.join(GECICI, 'llama.cpp')
if not os.path.isdir(LC):
    kos(['git', 'clone', 'https://github.com/ggml-org/llama.cpp', LC])
    kos(['git', '-C', LC, 'checkout', '-q', LLAMA_SHA])
kos(f'pip install -q sentencepiece protobuf "numpy<2.3" 2>&1 | tail -2')
if not os.path.exists(os.path.join(LC, 'build/bin/llama-perplexity')):
    kos(f'cd {LC} && cmake -B build -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release > /dev/null && '
        f'cmake --build build -j{os.cpu_count()} --target llama-tokenize llama-quantize llama-perplexity 2>&1 | tail -3')
print(f'[gguf] kod {KOMMIT}, llama.cpp {LLAMA_SHA}, {time.time()-T0:.0f} sn', flush=True)

# 2) girdiler. JIFRAF_ADAYLAR: virgülle sft_hf klasör adları (SFT v3: sft_hf,sft_hf_e1); her aday ayrı alt klasöre
ADAYLAR = os.environ.get('JIFRAF_ADAYLAR', 'sft_hf,sft_hf_e1').split(',')
NICEM = os.environ.get('JIFRAF_NICEM', 'Q8_0').split(',')
hf = {os.path.basename(os.path.dirname(p)): os.path.dirname(p) for p in bul('config.json')}
ADAY = [(a, hf[a]) for a in ADAYLAR if a in hf]
assert ADAY, f'sft_hf bulunamadı ({ADAYLAR}): SFT çıktı veri setini girdi olarak ekleyin'
print('[gguf] adaylar:', ADAY, flush=True)
sohbet = bul('sohbet_tr.jsonl')
DAVR = os.path.join(DEPO, 'veri/sft_tr/davranis_tr.jsonl')
DAVR_TEST = os.path.join(DEPO, 'veri/sft_tr/davranis_test.jsonl')
KALIB = sohbet[0] if sohbet else DAVR
print('[gguf] kalibrasyon verisi:', KALIB, flush=True)
S = [sys.executable, '-u', os.path.join(DEPO, 'scripts/gguf_ollama.py')]
satirlar = [json.loads(s) for y in (DAVR_TEST, DAVR) for s in open(y, encoding='utf-8')]
if sohbet:
    with open(sohbet[0], encoding='utf-8') as f:
        satirlar += [json.loads(s) for _, s in zip(range(400), f)]
metin = '\n\n'.join(m['content'] for o in satirlar for m in o.get('messages', []) if isinstance(m.get('content'), str) and m['content'])
METIN = os.path.join(GECICI, 'ppl_metin.txt')
open(METIN, 'w', encoding='utf-8').write(metin)
ozet_tum = {}
for ad, SFT in ADAY:
    C = os.path.join(CIKTI, ad); os.makedirs(C, exist_ok=True)
    for f in ('logit_bias.npy', 'tok_64k.model', 'tok_sohbet.model', 'ozel_tokenlar.json'):
        assert os.path.exists(os.path.join(SFT, f)), f'{ad}: {f} eksik'
    KATLI = os.path.join(GECICI, 'katli_' + ad)
    # 3) bias katlama
    kos(S + ['katla', '--hf', SFT, '--veri', KALIB, '--cikis', KATLI, '--n-kalib', '60000', '--n-test', '20000',
             '--kl-adim', '300', '--atla', '1000' if sohbet else '0'])
    shutil.copy(os.path.join(KATLI, 'katlama_ozet.json'), C)
    # 4) GGUF + sözlük sınaması (sözlük adaylar arasında aynı; yine de her aday için kısa sınama)
    F16 = os.path.join(GECICI, f'{ad}-f16.gguf')
    kos(S + ['donustur', '--hf', KATLI, '--llama-cpp', LC, '--cikis', F16, '--sozluk', 't5'])
    SOZ = os.path.join(GECICI, f'{ad}-sozluk.gguf')
    kos(S + ['donustur', '--hf', KATLI, '--llama-cpp', LC, '--cikis', SOZ, '--sozluk', 't5', '--yalniz-sozluk'])
    kos(S + ['sozluk_sina', '--gguf', SOZ, '--hf', KATLI, '--llama-cpp', LC, '--veri', DAVR_TEST, '--n', '200',
             '--cikis', os.path.join(C, 'sozluk_sina_davranis_test.json')])
    # 5) nicemleme
    Q = {}
    for q in NICEM:
        Q[q] = os.path.join(C, f'jifraf2b-{ad}-{q}.gguf')
        kos([os.path.join(LC, 'build/bin/llama-quantize'), F16, Q[q], q])
    # 6) perplexity: PyTorch (gerçek bias / bias'sız / katlı) ve llama.cpp (f16 + nicemler), aynı metin
    kos(S + ['ppl_kiyas', '--hf', SFT, '--katli', KATLI, '--gguf', F16, *Q.values(), '--metin', METIN,
             '--llama-cpp', LC, '--parca', '40', '--cikis', os.path.join(C, 'ppl_kiyas.json')])
    # 7) Modelfile (v2 ölçümüyle aynı ayarlar: eşli kıyas bozulmasın)
    for q in Q:
        kos(S + ['modelfile', '--gguf', Q[q], '--cikis', os.path.join(C, f'Modelfile.{q}')])
    oz = {'sft_hf': SFT}
    for f in ('katlama_ozet.json', 'sozluk_sina_davranis_test.json', 'ppl_kiyas.json'):
        oz[f[:-5]] = json.load(open(os.path.join(C, f), encoding='utf-8'))
    ozet_tum[ad] = oz
    for f in (F16, SOZ):
        os.remove(f)
    shutil.rmtree(KATLI)
    print(f'[gguf] {ad} bitti, {time.time()-T0:.0f} sn', flush=True)
ozet = {'kod': KOMMIT, 'llama_cpp': LLAMA_SHA, 'kalibrasyon': KALIB, 'sure_dk': round((time.time() - T0) / 60, 1), 'adaylar': ozet_tum}
json.dump(ozet, open(os.path.join(CIKTI, 'ozet.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('[gguf] BİTTİ', json.dumps({k: ozet[k] for k in ('kod', 'sure_dk')}), flush=True)
