"""SFT v3 defteri: kaggle/jifraf2b_sft_t4.ipynb (v2) + JIFRAF davranış verisi (KOL C + CulTURLU v6).

Tek değişken veri (tarif donuk). Üçüncü göz (24 Ara, Opus 5.5) önerileri:
  - davranış verisi yukarı örneklenmez (x2 yok: davranis_tr yalnız k0 kopyası)
  - genel sohbet ~15K -> JIFRAF_SOHBET_AZAMI (varsayılan 5000, md5(id) sırasıyla kararlı seçim); ajan verisi v2'deki gibi yarıya
  - KOL C ∪ v6: ilk kullanıcı mesajına göre tekilleştirilir, çakışmada KOL C tutulur; >3000 karakter cevaplar atılır
  - her epoch sonu ayrı aday (lora_t4.py --epoch-kayit): sft_hf_e1 ve sft_hf (epoch 2)
Girdi: Kaggle dataset jifraf-davranis-kolc-v6 (jifraf_egitim_kol_C.jsonl, v6_karisim.jsonl) + v2 defterinin girdileri
(sft-tr-veri, faz1-kayit, sinav-tr, hazirlik). DİKKAT: önceki SFT çıktısı (sft_hf) girdi yapılmamalı, yoksa eğitim atlanır.
Kullanım: python scripts/make_sft_v3_nb.py <kod_dizini (lora_t4.py yamalı sohbet/ kodu)>"""
import base64
import io
import json
import os
import sys
import zipfile

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GIRIS = os.path.join(KOK, 'kaggle', 'jifraf2b_sft_t4.ipynb')
CIKIS = os.path.join(KOK, 'kaggle', 'jifraf2b_sft_v3.ipynb')

ESKI_EK = "        EK = [S('sohbet', 'davranis_tr.jsonl')] if DAVRANIS else []\n"
YENI_EK = r'''        # SFT v3 (24 Ara): genel sohbet azaltılır, JIFRAF davranış verisi (KOL C ∪ v6) bir kez eklenir
        SOHBET_AZAMI = int(os.environ.get('JIFRAF_SOHBET_AZAMI', '5000'))
        _md5 = lambda x: int(hashlib.md5(str(x).encode()).hexdigest(), 16)
        _v3 = {'suzme': _sz}
        for _o in _veri2:
            if 'sohbet' in os.path.basename(_o) and SOHBET_AZAMI > 0:
                _rs = [json.loads(_l) for _l in open(_o, encoding='utf-8') if _l.strip()]
                _rs.sort(key=lambda r: _md5('v3:' + str(r.get('id'))))
                with open(_o, 'w', encoding='utf-8') as _fo:
                    for _r in _rs[:SOHBET_AZAMI]:
                        _fo.write(json.dumps(_r, ensure_ascii=False) + '\n')
                _v3['sohbet'] = [len(_rs), min(len(_rs), SOHBET_AZAMI)]
        EK = []
        if DAVRANIS:  # v2'de x2 tekrarlıydı (k0, k1); v3'te yalnız k0
            _dv = os.path.join(SUZ, 'davranis_tr_tek.jsonl'); _n = 0
            with open(_dv, 'w', encoding='utf-8') as _fo:
                for _l in open(S('sohbet', 'davranis_tr.jsonl'), encoding='utf-8'):
                    if _l.strip() and json.loads(_l)['id'].endswith('-k0'):
                        _fo.write(_l if _l.endswith('\n') else _l + '\n'); _n += 1
            EK.append(_dv); _v3['davranis_tr'] = _n
        _ilk = lambda r: next((str(m.get('content') or '').strip().lower() for m in r['messages'] if m.get('role') == 'user'), '')
        _uzun = lambda r: max((len(str(m.get('content') or '')) for m in r['messages'] if m.get('role') == 'assistant'), default=0) > AZAMI_CEVAP
        _kolc = bul('jifraf_egitim_kol_C.jsonl'); _v6 = bul('v6_karisim.jsonl')
        assert _kolc and _v6, 'jifraf-davranis-kolc-v6 dataset girdisi eksik (jifraf_egitim_kol_C.jsonl, v6_karisim.jsonl)'
        _jd = os.path.join(SUZ, 'jifraf_davranis_v3.jsonl'); _gor = set(); _say = {'kolc': 0, 'v6': 0, 'v6_cakisan': 0, 'uzun': 0}
        with open(_jd, 'w', encoding='utf-8') as _fo:
            for _ad, _yol in (('kolc', _kolc[0]), ('v6', _v6[0])):
                _kume = set()
                for _i, _l in enumerate(open(_yol, encoding='utf-8')):
                    if not _l.strip():
                        continue
                    _r = json.loads(_l); _q = _ilk(_r)
                    if _ad == 'v6' and _q in _gor:
                        _say['v6_cakisan'] += 1; continue
                    if _uzun(_r):
                        _say['uzun'] += 1; continue
                    _kume.add(_q)
                    _k = 'jifraf/' + _ad + ('/' + str(_r['kaynak']).split(':')[0] if _r.get('kaynak') else '')
                    _fo.write(json.dumps({'id': f'{_ad}-{_i:04d}', 'kaynak': _k, 'messages': _r['messages']}, ensure_ascii=False) + '\n')
                    _say[_ad] += 1
                _gor |= _kume
        EK.append(_jd); _v3['jifraf'] = _say
        print('[v3 veri]', json.dumps(_v3, ensure_ascii=False), flush=True)
        json.dump(_v3, open(os.path.join(CIKTI, 'veri_v3_ozet.json'), 'w'), ensure_ascii=False, indent=1)
'''
YAMALAR = [
    (ESKI_EK, YENI_EK),
    ("       '--rank', RANK, '--alpha', str(2 * int(RANK)), '--azami-dk', f'{max(5.0, kalan):.0f}']\n",
     "       '--rank', RANK, '--alpha', str(2 * int(RANK)), '--azami-dk', f'{max(5.0, kalan):.0f}', '--epoch-kayit']\n"),
    ("    shutil.move(BIRLESIK, SFT_HF)\n",
     "    shutil.move(BIRLESIK, SFT_HF)\n"
     "SFT_HF_E1 = os.path.join(CIKTI, 'sft_hf_e1')\n"
     "if os.path.exists(os.path.join(LORA, 'birlesik_e1', 'model.safetensors')) and not os.path.exists(SFT_HF_E1):\n"
     "    shutil.move(os.path.join(LORA, 'birlesik_e1'), SFT_HF_E1)\n"
     "_E1 = ['--model', f'sft_e1={SFT_HF_E1}'] if os.path.exists(os.path.join(SFT_HF_E1, 'model.safetensors')) else []\n"),
    ("'--model', f'sft_lora={SFT_HF}', '--sorular', SORULAR,", "'--model', f'sft_lora={SFT_HF}', *_E1, '--sorular', SORULAR,"),
    ("'--model', f'sft_lora={SFT_HF}', '--sohbet', S('sohbet', 'davranis_test.jsonl'),",
     "'--model', f'sft_lora={SFT_HF}', *_E1, '--sohbet', S('sohbet', 'davranis_test.jsonl'),"),
]


def main():
    kod = sys.argv[1]
    nb = json.load(open(GIRIS, encoding='utf-8'))
    hucre = next(c for c in nb['cells'] if c['cell_type'] == 'code')
    s = ''.join(hucre['source'])
    for eski, yeni in YAMALAR:
        assert s.count(eski) == 1, ('yama yeri bulunamadı', eski[:80])
        s = s.replace(eski, yeni)
    bas = s.index("CODE_B64 = '") + len("CODE_B64 = '"); son = s.index("'", bas)
    eski_zip = zipfile.ZipFile(io.BytesIO(base64.b64decode(s[bas:son])))
    tampon = io.BytesIO()
    with zipfile.ZipFile(tampon, 'w', zipfile.ZIP_DEFLATED) as z:
        for ad in eski_zip.namelist():
            yerel = os.path.join(kod, ad)
            z.writestr(ad, open(yerel, 'rb').read() if os.path.exists(yerel) else eski_zip.read(ad))
    s = s[:bas] + base64.b64encode(tampon.getvalue()).decode() + s[son:]
    hucre['source'] = s.splitlines(keepends=True)
    hucre['outputs'] = []; hucre['execution_count'] = None
    md = next(c for c in nb['cells'] if c['cell_type'] == 'markdown')
    md['source'] = ['# JIFRAF-2B SFT v3: JIFRAF davranış verisi (KOL C ∪ v6)\n\n',
                    'v2 tarifinin aynısı; tek değişken veri. Genel sohbet 5000 örneğe indirilir, davranış verisi bir kez eklenir, '
                    'epoch 1 ve epoch 2 ayrı aday olarak kaydedilir (sft_hf_e1, sft_hf). Girdiler: jifraf-davranis-kolc-v6, '
                    'jifraf2b-sft-tr-veri, jifraf2b-faz1-kayit, jifraf2b-sinav-tr, jifraf2b-hazirlik. Hızlandırıcı: GPU T4 x2.\n']
    json.dump(nb, open(CIKIS, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('yazıldı', CIKIS)


if __name__ == '__main__':
    main()
