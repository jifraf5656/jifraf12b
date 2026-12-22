# JIFRAF-2B sohbet modeli -> Ollama'da açılan standart GGUF (Kaggle CPU, internet AÇIK).
# Girdiler (Add Input): newaff/jifraf2b-sft-lora2-cikti (sft_hf), isteğe bağlı newaff/jifraf2b-sft-tr-veri (sohbet_tr.jsonl).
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
    r = subprocess.run(cmd, shell=isinstance(cmd, str), text=True, capture_output=True, **kw)
    print((r.stdout + r.stderr)[-4000:], flush=True)
    if r.returncode:
        raise SystemExit(f'komut başarısız ({r.returncode})')
    return r.stdout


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

# 2) girdiler
hf = [os.path.dirname(p) for p in bul('config.json') if os.path.basename(os.path.dirname(p)) == 'sft_hf']
assert hf, 'sft_hf bulunamadı: jifraf2b-sft-lora2-cikti girdisini ekleyin'
SFT = hf[0]
print('[gguf] sft_hf:', SFT, os.listdir(SFT), flush=True)
for f in ('logit_bias.npy', 'tok_64k.model', 'tok_sohbet.model', 'ozel_tokenlar.json'):
    assert os.path.exists(os.path.join(SFT, f)), f'{f} eksik'
sohbet = bul('sohbet_tr.jsonl')
DAVR = os.path.join(DEPO, 'veri/sft_tr/davranis_tr.jsonl')
DAVR_TEST = os.path.join(DEPO, 'veri/sft_tr/davranis_test.jsonl')
KALIB = sohbet[0] if sohbet else DAVR
print('[gguf] kalibrasyon verisi:', KALIB, flush=True)

S = [sys.executable, os.path.join(DEPO, 'scripts/gguf_ollama.py')]
KATLI = os.path.join(GECICI, 'katli_hf')

# 3) bias katlama
kos(S + ['katla', '--hf', SFT, '--veri', KALIB, '--cikis', KATLI, '--n-kalib', '60000', '--n-test', '20000',
         '--kl-adim', '300', '--atla', '1000' if sohbet else '0'])
shutil.copy(os.path.join(KATLI, 'katlama_ozet.json'), CIKTI)

# 4) GGUF + sözlük sınaması
F16 = os.path.join(GECICI, 'jifraf2b-f16.gguf')
kos(S + ['donustur', '--hf', KATLI, '--llama-cpp', LC, '--cikis', F16, '--sozluk', 't5'])
SOZ = os.path.join(GECICI, 'sozluk_t5.gguf')
kos(S + ['donustur', '--hf', KATLI, '--llama-cpp', LC, '--cikis', SOZ, '--sozluk', 't5', '--yalniz-sozluk'])
kos(S + ['sozluk_sina', '--gguf', SOZ, '--hf', KATLI, '--llama-cpp', LC, '--veri', KALIB, '--n', '1000',
         '--cikis', os.path.join(CIKTI, 'sozluk_sina.json')])
kos(S + ['sozluk_sina', '--gguf', SOZ, '--hf', KATLI, '--llama-cpp', LC, '--veri', DAVR_TEST, '--n', '200',
         '--cikis', os.path.join(CIKTI, 'sozluk_sina_davranis_test.json')])

# 5) nicemleme
Q = {}
for q in ('Q8_0', 'Q4_K_M'):
    Q[q] = os.path.join(CIKTI, f'jifraf2b-{q}.gguf')
    kos([os.path.join(LC, 'build/bin/llama-quantize'), F16, Q[q], q])

# 6) perplexity: PyTorch (gerçek bias / bias'sız / katlı) ve llama.cpp (f16, Q8_0, Q4_K_M), aynı metin
satirlar = [json.loads(s) for y in (DAVR_TEST, DAVR) for s in open(y, encoding='utf-8')]
if sohbet:
    with open(sohbet[0], encoding='utf-8') as f:
        ek = [json.loads(s) for _, s in zip(range(400), f)]
    satirlar += ek
metin = '\n\n'.join(m['content'] for o in satirlar for m in o.get('messages', []) if isinstance(m.get('content'), str) and m['content'])
METIN = os.path.join(GECICI, 'ppl_metin.txt')
open(METIN, 'w', encoding='utf-8').write(metin)
kos(S + ['ppl_kiyas', '--hf', SFT, '--katli', KATLI, '--gguf', F16, Q['Q8_0'], Q['Q4_K_M'], '--metin', METIN,
         '--llama-cpp', LC, '--parca', '40', '--cikis', os.path.join(CIKTI, 'ppl_kiyas.json')])

# 7) Modelfile'lar ve özet
for q in Q:
    kos(S + ['modelfile', '--gguf', Q[q], '--cikis', os.path.join(CIKTI, f'Modelfile.{q}')])
ozet = {'kod': KOMMIT, 'llama_cpp': LLAMA_SHA, 'sft_hf': SFT, 'kalibrasyon': KALIB, 'sure_dk': round((time.time() - T0) / 60, 1)}
for f in ('katlama_ozet.json', 'sozluk_sina.json', 'sozluk_sina_davranis_test.json', 'ppl_kiyas.json'):
    ozet[f[:-5]] = json.load(open(os.path.join(CIKTI, f), encoding='utf-8'))
json.dump(ozet, open(os.path.join(CIKTI, 'ozet.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('[gguf] BİTTİ', json.dumps({k: ozet[k] for k in ('kod', 'sure_dk')}), flush=True)
