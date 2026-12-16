#!/usr/bin/env python3
"""JIFRAF-2B sohbet ayarı (SFT) için açık lisanslı Türkçe talimat verisi derleyici.

Ne yapar:
  1. Lisansı ve üretici modeli doğrulanmış kaynakları Hugging Face'ten indirir
     (ya da --yerel-dizin ile önceden indirilmiş dosyaları okur).
  2. Her kaynağı ortak biçime çevirir:
       sohbet_tr.jsonl   -> {"messages": [{"role": "user"|"assistant", "content": ...}, ...]}
       ajan_json_tr.jsonl -> {"tools": [...], "messages": [user, assistant(tool_calls)], "hedef_json": "..."}
  3. Süzer: Türkçe denetimi, uzunluk, kimlik/kısıtlı model izi (Gemma, Gemini, ChatGPT, Claude ...),
     bozuk araç çağrısı, yinelenen örnek.
  4. degerlendirme/sinav_tr sorularıyla 8-gram sızıntı denetimi yapar; sızan örneği atar.
  5. Lisans tablosunu, sızıntı raporunu ve kaynak başına sayım özetini yazar.

Kullanım (Kaggle, internet açık):
  pip install -q huggingface_hub pyarrow
  python derle_sft_tr.py --sinav /kaggle/working/jifraf12b/degerlendirme/sinav_tr/tum_sorular.jsonl --cikti /kaggle/working/sft_tr

Windows (PowerShell):
  py -m pip install huggingface_hub pyarrow
  py derle_sft_tr.py --sinav ..\\jifraf12b\\degerlendirme\\sinav_tr\\tum_sorular.jsonl --cikti .\\sft_tr

İsteğe bağlı (üretici modeli DOĞRULANAMAYAN) kaynaklar varsayılan olarak kapalıdır;
--istege-bagli oasst1_tr,fc20k ile açılır ve çıktıda ayrı işaretlenir.

Bağımlılık: huggingface_hub (yalnız indirme için), pyarrow (parquet için). Gerisi standart kitaplık.
"""
import argparse, csv, gzip, hashlib, io, json, os, random, re, sys, unicodedata
from collections import Counter, defaultdict

# ---------------------------------------------------------------------------
# Kaynaklar. Lisans ve üretici bilgisi 15 Aralık 2026'da kaynak sayfalarından okundu
# (ayrıntı ve bağlantılar lisans_tablosu.md'de).
# ---------------------------------------------------------------------------
KAYNAKLAR = {
    'aya': dict(
        tur='sohbet', varsayilan=True,
        repo='CohereLabs/aya_dataset', yedek_repo='CohereForAI/aya_dataset',
        desen=[r'^data/train-.*\.parquet$', r'train.*\.parquet$'],
        lisans='Apache-2.0', uretim='İnsan yazımı (Aya gönüllüleri)',
        not_='Yalnız train bölmesi; test bölmesi Aya değerlendirmesinde kullanıldığı için alınmaz.'),
    'oasst2': dict(
        tur='sohbet', varsayilan=True,
        repo='OpenAssistant/oasst2',
        desen=[r'^2023-11-05_oasst2_all\.messages\.jsonl\.gz$'],
        lisans='Apache-2.0', uretim='İnsan yazımı (Open Assistant gönüllüleri); synthetic=True mesajlar atılır',
        not_='lang=tr ağaçları; silinmiş, incelemeden geçmemiş ve sentetik mesajlar atılır.'),
    'muri': dict(
        tur='sohbet', varsayilan=True,
        repo='akoksal/muri-it-language-split',
        desen=[r'^tur/train-.*\.parquet$'],
        lisans='Apache-2.0',
        uretim='Cevaplar insan yazımı metin (CulturaX, Wikipedia); talimatlar Mixtral-8x7B (Apache-2.0) '
               'ile ters üretim, çeviri MADLAD-400-3B-MT (Apache-2.0)',
        not_='Cevap metinleri web/Wikipedia kaynaklı; özgün metinlerin telif durumu kaynaklarına bağlı.'),
    'toolcall10k': dict(
        tur='ajan', varsayilan=True,
        repo='atasoglu/turkish-tool-calling-10k',
        desen=[r'^data/train.*\.(parquet|jsonl)$', r'train.*\.(parquet|jsonl)$', r'\.parquet$'],
        yedek_revizyon=('refs/convert/parquet', [r'^default/train/.*\.parquet$']),
        lisans='MIT',
        uretim='qwen/qwen3-235b-a22b-2507 (Apache-2.0): problem üretici, araç çağırıcı ve yargıç',
        not_='Yalnız judge verdict=accept ve puanı eşiğin üstündekiler; bozuk JSON argümanlar atılır.'),
    # ---- İsteğe bağlı: üretici model doğrulanamadı ----
    'oasst1_tr': dict(
        tur='sohbet', varsayilan=False,
        repo='UnderstandLing/oasst1_tr',
        desen=[r'^data/train-.*\.parquet$', r'train.*\.parquet$'],
        lisans='Apache-2.0',
        uretim='OASST1 (insan) makine çevirisi; çeviri modeli kartta yazmıyor (LLaMa2lang: OPUS/M2M/MADLAD/NLLB/Tower olabilir)',
        not_='DOĞRULANAMADI: NLLB, M2M ya da Tower kullanıldıysa model lisansı ticari olmayan (CC BY-NC).'),
    'fc20k': dict(
        tur='ajan', varsayilan=False,
        repo='atasoglu/turkish-function-calling-20k',
        desen=[r'^data/train.*\.parquet$', r'\.parquet$'],
        lisans='MIT',
        uretim='Araçlar argilla-warehouse/python-seed-tools; üretici model kartta yazmıyor',
        not_='DOĞRULANAMADI: hangi modelle üretildiği belirtilmemiş.'),
}

# ---------------------------------------------------------------------------
# Normalleştirme: degerlendirme/sinav_tr/sizinti_denetimi.py ile birebir aynı.
# ---------------------------------------------------------------------------
SOZCUK = re.compile(r'\w+', re.UNICODE)


def normallestir(metin):
    metin = unicodedata.normalize('NFKC', metin)
    metin = metin.replace('I', 'ı').replace('İ', 'i').lower()
    metin = metin.replace('̇', '')
    return SOZCUK.findall(metin)


def ngramlar(sozcukler, n):
    return [' '.join(sozcukler[i:i + n]) for i in range(len(sozcukler) - n + 1)]


def eval_parcalari(r):
    parcalar = []
    if r.get('pasaj'):
        parcalar.append(('pasaj', r['pasaj']))
    sec = r.get('secenekler') or {}
    parcalar.append(('soru', ' '.join([r.get('soru', '')] + [str(v) for v in sec.values()])))
    return parcalar


def sinav_yukle(yol, n):
    gram_sahip = defaultdict(set)
    sorular = 0
    for satir in open(yol, encoding='utf-8'):
        if not satir.strip():
            continue
        r = json.loads(satir)
        sorular += 1
        for _, metin in eval_parcalari(r):
            for g in ngramlar(normallestir(metin), n):
                gram_sahip[g].add(r['id'])
    return gram_sahip, sorular


# ---------------------------------------------------------------------------
# Dosya okuma
# ---------------------------------------------------------------------------
def satirlar(yol):
    if yol.endswith('.parquet'):
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(yol)
        for parti in pf.iter_batches(batch_size=2048):
            yield from parti.to_pylist()
        return
    ac = gzip.open if yol.endswith('.gz') else open
    with ac(yol, 'rt', encoding='utf-8') as f:
        if yol.endswith('.json'):
            veri = json.load(f)
            yield from (veri if isinstance(veri, list) else veri.get('data', []))
            return
        for s in f:
            s = s.strip()
            if s:
                yield json.loads(s)


def hf_indir(ad, k, onbellek):
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    denemeler = [(k['repo'], None, k['desen'])]
    if k.get('yedek_repo'):
        denemeler.append((k['yedek_repo'], None, k['desen']))
    if k.get('yedek_revizyon'):
        rev, desen = k['yedek_revizyon']
        denemeler.append((k['repo'], rev, desen))
    son_hata = None
    for repo, rev, desenler in denemeler:
        try:
            dosyalar = api.list_repo_files(repo, repo_type='dataset', revision=rev)
        except Exception as e:  # ağ, yetki ya da ad hatası
            son_hata = e
            continue
        for d in desenler:
            secilen = sorted(f for f in dosyalar if re.search(d, f))
            if secilen:
                yollar = [hf_hub_download(repo, f, repo_type='dataset', revision=rev,
                                          cache_dir=onbellek) for f in secilen]
                print(f'  [{ad}] {repo}@{rev or "main"}: {len(yollar)} dosya', file=sys.stderr)
                return yollar
    raise RuntimeError(f'{ad}: dosya bulunamadı ({son_hata})')


def yerel_bul(ad, dizin):
    yollar = []
    for d in sorted(os.listdir(dizin)):
        if d.split('.')[0] == ad or d.startswith(ad + '_') or d.startswith(ad + '-'):
            yollar.append(os.path.join(dizin, d))
    return yollar


# ---------------------------------------------------------------------------
# Süzgeçler
# ---------------------------------------------------------------------------
TR_HARF = set('çğıöşüÇĞİÖŞÜ')
TR_SIK = set('ve bir bu da de için ile ne çok daha olarak gibi en ki mi ancak ya her olan '
             'kadar sonra değil var yok nasıl neden hangi şu ben sen biz siz onlar'.split())
MODEL_ADI = (r'(gemma|gemini|bard|chatgpt|gpt-?3(\.5)?|gpt-?4o?|openai|claude|anthropic|'
             r'llama|meta ai|copilot|deepmind|qwen|mistral|deepseek)')
# Asistanın kendini başka bir model ya da şirketin modeli olarak tanıtması (kimlik izi).
# Yalnız bir modelin ADININ geçmesi atma nedeni değildir (ör. Wikipedia metni); sayılır ama tutulur.
KIMLIK_IZI = re.compile(
    r'\b(ben|adım|ismim)\b[^.\n]{0,80}\b' + MODEL_ADI + r'\b'
    r'|\b' + MODEL_ADI + r'\b[^.\n]{0,40}\btarafından\s+(eğitil|geliştiril|oluşturul|yaratıl)'
    r'|\b(i am|i\'m)\b[^.\n]{0,40}\b' + MODEL_ADI + r'\b', re.IGNORECASE)
MODEL_ADI_RE = re.compile(r'\b' + MODEL_ADI + r'\b', re.IGNORECASE)


EN_SIK = set('the and of to is in that it for you with are this was be on not have what how'.split())


def turkce_mi(metin):
    """Kaynaklar zaten Türkçe etiketli; bu yalnız çevrilmemiş İngilizce ya da başka yazıyla
    gelmiş metni yakalar. Kısa Türkçe sorular ("Yapay zeka nedir?") geçer."""
    s = normallestir(metin)
    if not s:
        return False
    latin = sum(1 for c in metin if c.isalpha() and (c.isascii() or c in TR_HARF))
    harf = sum(1 for c in metin if c.isalpha())
    if harf and latin / harf < 0.8:
        return False
    tr = sum(1 for w in s if w in TR_SIK) / len(s) + (0.05 if any(c in TR_HARF for c in metin) else 0)
    en = sum(1 for w in s if w in EN_SIK) / len(s)
    return not (en >= 0.12 and en > tr)


def kimlik_izi_var(asistan_metni):
    return bool(KIMLIK_IZI.search(asistan_metni))


def ozet_anahtari(metinler):
    return hashlib.sha1(' '.join(' '.join(normallestir(m)) for m in metinler).encode()).hexdigest()


# ---------------------------------------------------------------------------
# Dönüştürücüler (kaynak satırı -> ortak kayıt ya da (None, gerekçe))
# ---------------------------------------------------------------------------
def sohbet_kaydi(mesajlar):
    return {'messages': [{'role': r, 'content': c.strip()} for r, c in mesajlar]}


def cevir_aya(satirlar_, ayar):
    for r in satirlar_:
        if r.get('language_code') != 'tur' and r.get('language') != 'Turkish':
            continue
        yield hashlib.sha1((r.get('inputs') or '').encode()).hexdigest()[:12], \
            sohbet_kaydi([('user', r.get('inputs') or ''), ('assistant', r.get('targets') or '')])


def cevir_oasst2(satirlar_, ayar):
    mesaj, cocuk = {}, defaultdict(list)
    for r in satirlar_:
        if r.get('lang') != 'tr':
            continue
        if r.get('deleted') or r.get('synthetic') or r.get('model_name'):
            continue
        if r.get('review_result') is False:
            continue
        mesaj[r['message_id']] = r
        if r.get('parent_id'):
            cocuk[r['parent_id']].append(r['message_id'])

    def sira(mid):
        rank = mesaj[mid].get('rank')
        return (rank if rank is not None else 99, mesaj[mid].get('created_date') or '')

    kokler = [m for m, r in mesaj.items() if not r.get('parent_id') and r.get('role') == 'prompter']
    for kok in kokler:
        yol, simdiki = [], kok
        while simdiki:
            r = mesaj[simdiki]
            yol.append(('user' if r['role'] == 'prompter' else 'assistant', r['text']))
            adaylar = [c for c in cocuk.get(simdiki, []) if c in mesaj]
            simdiki = min(adaylar, key=sira) if adaylar else None
        while yol and yol[-1][0] != 'assistant':
            yol.pop()
        if len(yol) >= 2:
            yield kok, sohbet_kaydi(yol)


def cevir_muri(satirlar_, ayar):
    for i, r in enumerate(satirlar_):
        cikti = r.get('output') or ''
        if not (ayar.muri_min <= len(cikti) <= ayar.muri_max):
            continue
        yield f'muri-{i}', sohbet_kaydi([('user', r.get('input') or ''), ('assistant', cikti)])


def cevir_oasst1_tr(satirlar_, ayar):
    # oasst1 mesaj tablosu biçiminde (message_id, parent_id, role, text, rank ...)
    satirlar_ = ({**r, 'lang': 'tr'} for r in satirlar_)
    yield from cevir_oasst2(satirlar_, ayar)


def json_coz(x):
    if isinstance(x, str):
        try:
            return json.loads(x)
        except json.JSONDecodeError:
            return None
    return x


def arac_cagrilarini_dogrula(cagrilar, araclar):
    """Bozuksa (None, gerekçe), sağlamsa ([{name, arguments(dict)}], None)."""
    if not isinstance(cagrilar, list) or not cagrilar:
        return None, 'cagri_yok'
    tanim = {}
    for a in araclar or []:
        f = a.get('function', a) if isinstance(a, dict) else {}
        if f.get('name'):
            tanim[f['name']] = f.get('parameters') or {}
    temiz = []
    for c in cagrilar:
        f = c.get('function', c) if isinstance(c, dict) else {}
        ad = f.get('name')
        arg = json_coz(f.get('arguments', {}))
        if not ad or ad not in tanim:
            return None, 'bilinmeyen_arac'
        if not isinstance(arg, dict):
            return None, 'bozuk_arguman_json'
        eksik = [p for p in (tanim[ad].get('required') or []) if p not in arg]
        if eksik:
            return None, 'zorunlu_arguman_eksik'
        temiz.append({'name': ad, 'arguments': arg})
    return temiz, None


def ajan_kaydi(kullanici, araclar, cagrilar):
    hedef = json.dumps({'tool_calls': cagrilar}, ensure_ascii=False)
    return {
        'tools': araclar,
        'messages': [
            {'role': 'user', 'content': kullanici.strip()},
            {'role': 'assistant', 'content': '', 'tool_calls': [
                {'type': 'function', 'function': {'name': c['name'], 'arguments': c['arguments']}}
                for c in cagrilar]},
        ],
        'hedef_json': hedef,
    }


def cevir_toolcall10k(satirlar_, ayar):
    for r in satirlar_:
        yargic = json_coz(r.get('judge') or r.get('evaluation')) or {}
        if yargic.get('verdict', 'accept') != 'accept' or float(yargic.get('score', 1.0)) < ayar.yargic_esik:
            yield r.get('id'), (None, 'yargic_red')
            continue
        araclar = json_coz(r.get('tools')) or []
        mesajlar = json_coz(r.get('messages')) or []
        kullanici = next((m.get('content') for m in mesajlar if m.get('role') == 'user'), None)
        if not kullanici:
            yield r.get('id'), (None, 'kullanici_yok')
            continue
        cagrilar, hata = arac_cagrilarini_dogrula(json_coz(r.get('assistant_calls')), araclar)
        if hata:
            yield r.get('id'), (None, hata)
            continue
        yield r.get('id'), ajan_kaydi(kullanici, araclar, cagrilar)


def cevir_fc20k(satirlar_, ayar):
    for i, r in enumerate(satirlar_):
        araclar = json_coz(r.get('tools')) or []
        cagrilar, hata = arac_cagrilarini_dogrula(json_coz(r.get('answers')), araclar)
        if hata:
            yield f'fc20k-{i}', (None, hata)
            continue
        yield f'fc20k-{i}', ajan_kaydi(r.get('query') or '', araclar, cagrilar)


CEVIRICI = {'aya': cevir_aya, 'oasst2': cevir_oasst2, 'muri': cevir_muri,
            'toolcall10k': cevir_toolcall10k, 'oasst1_tr': cevir_oasst1_tr, 'fc20k': cevir_fc20k}


# ---------------------------------------------------------------------------
# Ana akış
# ---------------------------------------------------------------------------
def kayit_metinleri(kayit):
    for m in kayit['messages']:
        if m.get('content'):
            yield m['role'], m['content']
        for c in m.get('tool_calls') or []:
            yield m['role'], json.dumps(c['function']['arguments'], ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--sinav', required=True, help='degerlendirme/sinav_tr/tum_sorular.jsonl')
    ap.add_argument('--ek-sinav', nargs='*', default=[], help='Denetime eklenecek başka soru dosyaları (aynı biçim)')
    ap.add_argument('--cikti', required=True)
    ap.add_argument('--yerel-dizin', help='İndirme yerine buradaki <kaynak>.(parquet|jsonl|jsonl.gz) dosyalarını oku')
    ap.add_argument('--onbellek', default=None, help='HF indirme önbelleği')
    ap.add_argument('--istege-bagli', default='', help='Açılacak doğrulanamayan kaynaklar, ör. oasst1_tr,fc20k')
    ap.add_argument('--kapat', default='', help='Kapatılacak varsayılan kaynaklar, ör. muri')
    ap.add_argument('--n', type=int, default=8)
    ap.add_argument('--esik', type=int, default=1, help='Bu kadar ortak n-gram taşıyan örnek atılır')
    ap.add_argument('--yargic-esik', type=float, default=0.8)
    ap.add_argument('--muri-min', type=int, default=200)
    ap.add_argument('--muri-max', type=int, default=6000)
    ap.add_argument('--min-cevap', type=int, default=2, help='Asistan cevabında en az sözcük')
    ap.add_argument('--max-karakter', type=int, default=12000)
    ap.add_argument('--hedef-sohbet', type=int, default=0, help='0: süzgeçten geçenlerin hepsi')
    ap.add_argument('--hedef-ajan', type=int, default=0)
    ap.add_argument('--tohum', type=int, default=20261215)
    ayar = ap.parse_args()

    os.makedirs(ayar.cikti, exist_ok=True)
    acik = {a for a, k in KAYNAKLAR.items() if k['varsayilan']}
    acik |= {a for a in ayar.istege_bagli.split(',') if a}
    acik -= {a for a in ayar.kapat.split(',') if a}
    bilinmeyen = acik - set(KAYNAKLAR)
    if bilinmeyen:
        sys.exit(f'bilinmeyen kaynak: {bilinmeyen}')

    gram_sahip, soru_sayisi = sinav_yukle(ayar.sinav, ayar.n)
    for ek in ayar.ek_sinav:
        g2, s2 = sinav_yukle(ek, ayar.n)
        soru_sayisi += s2
        for g, ids in g2.items():
            gram_sahip[g] |= ids
    print(f'sınav: {soru_sayisi} soru, {len(gram_sahip)} farklı {ayar.n}-gram', file=sys.stderr)

    ozet = {}
    goruldu = set()
    havuz = {'sohbet': [], 'ajan': []}
    sizinti = {'n': ayar.n, 'esik': ayar.esik, 'soru_sayisi': soru_sayisi, 'atilan': [],
               'soru_basina': Counter()}

    for ad in KAYNAKLAR:
        if ad not in acik:
            continue
        k = KAYNAKLAR[ad]
        sayac = Counter()
        try:
            yollar = yerel_bul(ad, ayar.yerel_dizin) if ayar.yerel_dizin else hf_indir(ad, k, ayar.onbellek)
            if not yollar:
                raise RuntimeError('dosya yok')
        except Exception as e:
            print(f'  [{ad}] ATLANDI: {e}', file=sys.stderr)
            ozet[ad] = {'durum': f'atlandı: {e}'}
            continue

        def tum_satirlar():
            for y in yollar:
                yield from satirlar(y)

        for kimlik, kayit in CEVIRICI[ad](tum_satirlar(), ayar):
            sayac['okunan'] += 1
            if isinstance(kayit, tuple):
                sayac['atildi:' + kayit[1]] += 1
                continue
            metinler = list(kayit_metinleri(kayit))
            asistan = ' '.join(c for r, c in metinler if r == 'assistant')
            kullanici = ' '.join(c for r, c in metinler if r == 'user')
            tum = ' '.join(c for _, c in metinler)
            if k['tur'] == 'sohbet':
                if len(normallestir(asistan)) < ayar.min_cevap or len(kullanici.strip()) < 3:
                    sayac['atildi:kisa'] += 1
                    continue
                if len(tum) > ayar.max_karakter:
                    sayac['atildi:uzun'] += 1
                    continue
                if not (turkce_mi(kullanici) and turkce_mi(asistan)):
                    sayac['atildi:turkce_degil'] += 1
                    continue
                if kimlik_izi_var(asistan):
                    sayac['atildi:baska_model_kimligi'] += 1
                    continue
                if MODEL_ADI_RE.search(asistan):
                    sayac['bilgi:model_adi_geciyor_tutuldu'] += 1
            else:
                if not turkce_mi(kullanici):
                    sayac['atildi:turkce_degil'] += 1
                    continue
            anahtar = ozet_anahtari([c for _, c in metinler])
            if anahtar in goruldu:
                sayac['atildi:yinelenen'] += 1
                continue
            goruldu.add(anahtar)
            # 8-gram sızıntı denetimi
            ortak = Counter()
            for g in set(ngramlar(normallestir(tum), ayar.n)):
                for sid in gram_sahip.get(g, ()):
                    ortak[sid] += 1
            if ortak and max(ortak.values()) >= ayar.esik:
                sayac['atildi:sizinti'] += 1
                sizinti['atilan'].append({'kaynak': ad, 'kimlik': str(kimlik),
                                          'sorular': dict(ortak.most_common(5)),
                                          'ornek': tum[:160]})
                for sid in ortak:
                    sizinti['soru_basina'][sid] += 1
                continue
            kayit = {'id': f'{ad}-{sayac["tutulan"]:06d}', 'kaynak': k['repo'], 'lisans': k['lisans'],
                     'uretim': k['uretim'], 'dogrulandi': k['varsayilan'], **kayit}
            havuz[k['tur']].append(kayit)
            sayac['tutulan'] += 1
        ozet[ad] = dict(sayac)
        print(f'  [{ad}] {dict(sayac)}', file=sys.stderr)

    if not any(isinstance(v, dict) and v.get('okunan') for v in ozet.values()):
        sys.exit('Hiçbir kaynak okunamadı (Hugging Face erişimi var mı?). Çıktı yazılmadı.')
    rnd = random.Random(ayar.tohum)
    dosya_adi = {'sohbet': 'sohbet_tr.jsonl', 'ajan': 'ajan_json_tr.jsonl'}
    hedef = {'sohbet': ayar.hedef_sohbet, 'ajan': ayar.hedef_ajan}
    son_sayim = {}
    for tur, kayitlar in havuz.items():
        rnd.shuffle(kayitlar)
        if hedef[tur] and len(kayitlar) > hedef[tur]:
            kayitlar = kayitlar[:hedef[tur]]
        with open(os.path.join(ayar.cikti, dosya_adi[tur]), 'w', encoding='utf-8') as f:
            for r in kayitlar:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        son_sayim[tur] = Counter(r['id'].rsplit('-', 1)[0] for r in kayitlar)

    # Lisans tablosu (sayımlarla)
    with open(os.path.join(ayar.cikti, 'lisans_tablosu.csv'), 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['kaynak_kisa', 'hf_repo', 'tur', 'lisans', 'uretim_ve_model', 'dogrulandi',
                    'dahil', 'ciktidaki_ornek', 'not'])
        for ad, k in KAYNAKLAR.items():
            w.writerow([ad, k['repo'], k['tur'], k['lisans'], k['uretim'],
                        'evet' if k['varsayilan'] else 'HAYIR', 'evet' if ad in acik else 'hayır',
                        son_sayim.get(k['tur'], {}).get(ad, 0), k['not_']])

    sizinti['soru_basina'] = dict(sizinti['soru_basina'].most_common())
    sizinti['atilan_sayisi'] = len(sizinti['atilan'])
    with open(os.path.join(ayar.cikti, 'sizinti_raporu.json'), 'w', encoding='utf-8') as f:
        json.dump(sizinti, f, ensure_ascii=False, indent=1)
    with open(os.path.join(ayar.cikti, 'ozet.json'), 'w', encoding='utf-8') as f:
        json.dump({'kaynaklar': ozet,
                   'cikti': {t: {'toplam': sum(c.values()), **c} for t, c in son_sayim.items()},
                   'ayarlar': vars(ayar)}, f, ensure_ascii=False, indent=1)
    print(json.dumps({t: sum(c.values()) for t, c in son_sayim.items()}, ensure_ascii=False))


if __name__ == '__main__':
    main()
