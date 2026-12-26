"""SFT v4 (hesap aracı) defteri: kaggle/jifraf2b_sft_v3.ipynb (sft-v3-davranis 7f92007) + hesap aracı verisi + hesap ölçümü.

Tek değişken: v3 karışımına arac/hesap_veri.py ile üretilen 3000 araç örneği eklenir (karışımın ~%23'ü; üçüncü göz
%15 üst sınır dedi -> JIFRAF_HESAP_N varsayılanı 1800). Eğitim sonrası arac/hesap_araci.py ile sinav_tr matematik (100)
ve ayrılmış aile/kalıp seti (300) ölçülür; v3 ile aynı değerlendirmeler de koşar.
Kaggle: v3 defterini Copy & Edit (girdiler korunur), sonra File > Import Notebook > Link ile bu dosya.
Kullanım: python arac/make_sft_v4_nb.py"""
import base64, io, json, os, zipfile
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GIRIS = os.path.join(KOK, 'kaggle', 'jifraf2b_sft_v3.ipynb')
CIKIS = os.path.join(KOK, 'kaggle', 'jifraf2b_sft_v4_hesap.ipynb')
EK_DOSYA = ['arac/hesap_araci.py', 'arac/hesap_veri.py']

ESKI1 = "        EK.append(_jd); _v3['jifraf'] = _say\n"
YENI1 = ESKI1 + r'''        # SFT v4 (26 Ara): hesap aracı verisi (programatik, sinav_tr şablonlarından farklı aileler, 5 aile ayrılmış)
        _hv = os.path.join(SUZ, 'hesap_veri')
        _rch, _ = kos([PY, '-u', S('arac', 'hesap_veri.py'), '--out', _hv, '--n', os.environ.get('JIFRAF_HESAP_N', '1800')], cwd=S('arac'))
        assert _rch == 0, 'hesap_veri başarısız'
        EK.append(os.path.join(_hv, 'hesap_arac_egitim.jsonl'))
        _v3['hesap_arac'] = sum(1 for _ in open(os.path.join(_hv, 'hesap_arac_egitim.jsonl'), encoding='utf-8'))
        shutil.copy(os.path.join(_hv, 'hesap_arac_ayrik.jsonl'), os.path.join(CIKTI, 'hesap_arac_ayrik.jsonl'))
'''
ESKI2 = "print('[bitti]', round((time.time() - T0) / 60, 1), 'dk', flush=True)\n"
YENI2 = r'''# 5) Hesap aracı ölçümü: sinav_tr matematik + ayrılmış aile/kalıp seti (araçla aktarma, eşleşme, doğrudan)
_mat = os.path.join(CIKTI, 'matematik.jsonl')
with open(_mat, 'w', encoding='utf-8') as _fo:
    for _l in open(SORULAR, encoding='utf-8'):
        if _l.strip() and json.loads(_l).get('alan') == 'matematik':
            _fo.write(_l if _l.endswith('\n') else _l + '\n')
_E1h = ['--jifraf', f'v4_e1={SFT_HF_E1}'] if os.path.exists(os.path.join(SFT_HF_E1, 'model.safetensors')) else []
_env = {**os.environ, 'PYTHONPATH': S('sohbet'), 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'}
for _ad, _sor in (('mat', _mat), ('ayrik', os.path.join(CIKTI, 'hesap_arac_ayrik.jsonl'))):
    if os.path.exists(_sor):
        _rc, _ = kos([PY, '-u', S('arac', 'hesap_araci.py'), '--sorular', _sor, '--out', os.path.join(CIKTI, 'hesap_' + _ad),
                      '--jifraf', f'v4={SFT_HF}', *_E1h], env=_env, cwd=S('sohbet'))
        print('hesap ölçümü', _ad, 'rc', _rc, flush=True)
''' + ESKI2

def main():
    nb = json.load(open(GIRIS, encoding='utf-8'))
    h = next(c for c in nb['cells'] if c['cell_type'] == 'code')
    s = ''.join(h['source'])
    for e, y in ((ESKI1, YENI1), (ESKI2, YENI2)):
        assert s.count(e) == 1, e[:60]
        s = s.replace(e, y)
    b = s.index("CODE_B64 = '") + len("CODE_B64 = '"); son = s.index("'", b)
    eski = zipfile.ZipFile(io.BytesIO(base64.b64decode(s[b:son])))
    t = io.BytesIO()
    with zipfile.ZipFile(t, 'w', zipfile.ZIP_DEFLATED) as z:
        for ad in eski.namelist():
            z.writestr(ad, eski.read(ad))
        for ad in EK_DOSYA:
            z.write(os.path.join(KOK, ad), ad)
    s = s[:b] + base64.b64encode(t.getvalue()).decode() + s[son:]
    h['source'] = s.splitlines(keepends=True); h['outputs'] = []; h['execution_count'] = None
    md = next(c for c in nb['cells'] if c['cell_type'] == 'markdown')
    md['source'] = ['# JIFRAF-2B SFT v4: v3 + hesap aracı verisi\n\n',
                    'v3 tarifinin aynısı; tek değişken: arac/hesap_veri.py ile üretilen araç örnekleri (JIFRAF_HESAP_N, varsayılan 1800). '
                    'Sonda sinav_tr matematik ve ayrılmış aile setinde hesap aracı ölçümü. Girdiler v3 ile aynı. GPU T4 x2.\n']
    json.dump(nb, open(CIKIS, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('yazıldı', CIKIS, os.path.getsize(CIKIS))

if __name__ == '__main__':
    main()
