#!/usr/bin/env python3
"""JIFRAF değerlendirme seti için 8-gram sızıntı (kirlenme) denetimi.

Değerlendirme sorularındaki her 8 sözcüklük diziyi (8-gram) eğitim verisinde arar.
Bir soru, eğitim verisinde en az --esik kadar ortak 8-gram taşıyorsa "sızmış" sayılır.

Kullanım:
  python3 sizinti_denetimi.py --eval tum_sorular.jsonl --veri /kaggle/input/tr-web-hq /yol/dosya.jsonl \
      --rapor sizinti_raporu.json [--temiz-cikti temiz.jsonl] [--esik 1] [--n 8] [--is-parcacigi 4]

Veri olarak dosya ya da klasör verilebilir (klasörler özyinelemeli taranır).
Desteklenen biçimler: .jsonl .json .txt .md .csv .tsv .py .ipynb ve bunların .gz hâlleri; pyarrow varsa .parquet.
JSON satırlarında tüm metin alanları okunur ("text", "messages[].content", iç içe alanlar).
Normalleştirme: NFKC, Türkçe küçük harf (I->ı, İ->i), noktalama atılır, \\w+ sözcükleri.
Standart kitaplık dışında bağımlılığı yoktur (parquet için isteğe bağlı pyarrow).
"""
import argparse, gzip, io, json, os, re, sys, time, unicodedata
from collections import defaultdict
from multiprocessing import Pool

SOZCUK = re.compile(r'\w+', re.UNICODE)
METIN_UZANTI = {'.jsonl', '.json', '.txt', '.md', '.csv', '.tsv', '.py', '.ipynb'}


def normallestir(metin):
    metin = unicodedata.normalize('NFKC', metin)
    metin = metin.replace('I', 'ı').replace('İ', 'i').lower()
    metin = metin.replace('̇', '')  # tek başına kalan birleşik nokta
    return SOZCUK.findall(metin)


def ngramlar(sozcukler, n):
    return [' '.join(sozcukler[i:i + n]) for i in range(len(sozcukler) - n + 1)]


def eval_parcalari(r):
    """Bir sorudan denetlenecek metin parçaları: pasaj ayrı, soru+seçenekler birlikte."""
    parcalar = []
    if r.get('pasaj'):
        parcalar.append(('pasaj', r['pasaj']))
    sec = r.get('secenekler') or {}
    parcalar.append(('soru', ' '.join([r.get('soru', '')] + [str(v) for v in sec.values()])))
    return parcalar


def eval_yukle(yollar, n):
    gram_sahip = defaultdict(set)   # 8-gram -> {soru id}
    soru_gram = {}                  # soru id -> 8-gram sayısı
    kayitlar = []
    for y in yollar:
        for satir in open(y, encoding='utf-8'):
            if not satir.strip():
                continue
            r = json.loads(satir)
            kayitlar.append(r)
            toplam = set()
            for _, metin in eval_parcalari(r):
                for g in ngramlar(normallestir(metin), n):
                    gram_sahip[g].add(r['id'])
                    toplam.add(g)
            soru_gram[r['id']] = len(toplam)
    return kayitlar, gram_sahip, soru_gram


def metinleri_cikar(nesne):
    if isinstance(nesne, str):
        yield nesne
    elif isinstance(nesne, dict):
        for v in nesne.values():
            yield from metinleri_cikar(v)
    elif isinstance(nesne, list):
        for v in nesne:
            yield from metinleri_cikar(v)


def ac(yol):
    if yol.endswith('.gz'):
        return io.TextIOWrapper(gzip.open(yol, 'rb'), encoding='utf-8', errors='replace')
    return open(yol, encoding='utf-8', errors='replace')


def belgeler(yol, sutun):
    """(konum, metin) üretir."""
    taban = yol[:-3] if yol.endswith('.gz') else yol
    uzanti = os.path.splitext(taban)[1].lower()
    if uzanti == '.parquet':
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(yol)
        sutunlar = [sutun] if sutun in pf.schema.names else None
        sira = 0
        for parti in pf.iter_batches(batch_size=1024, columns=sutunlar):
            for satir in parti.to_pylist():
                sira += 1
                yield sira, '\n'.join(metinleri_cikar(satir))
        return
    with ac(yol) as f:
        if uzanti == '.jsonl':
            for i, satir in enumerate(f, 1):
                try:
                    yield i, '\n'.join(metinleri_cikar(json.loads(satir)))
                except json.JSONDecodeError:
                    yield i, satir
        elif uzanti in ('.json', '.ipynb'):
            icerik = f.read()
            try:
                yield 1, '\n'.join(metinleri_cikar(json.loads(icerik)))
            except json.JSONDecodeError:
                yield 1, icerik
        else:
            # büyük düz metin: 1 MB'lık parçalar; parça sınırında n-gram kaçmasın diye
            # her parçanın başına önceki parçanın son 500 karakteri eklenir
            kuyruk, sira = '', 0
            while True:
                parca = f.read(1 << 20)
                if not parca:
                    break
                sira += 1
                yield sira, kuyruk + parca
                kuyruk = parca[-500:]


def dosyalari_bul(yollar, haric=()):
    for y in yollar:
        if os.path.isdir(y):
            for kok, klasorler, dosyalar in os.walk(y):
                klasorler[:] = sorted(k for k in klasorler if k != '.git')
                for d in sorted(dosyalar):
                    tam = os.path.join(kok, d)
                    if not any(h in tam for h in haric):
                        yield tam
        else:
            yield y


def desteklenir(yol):
    taban = yol[:-3] if yol.endswith('.gz') else yol
    u = os.path.splitext(taban)[1].lower()
    return u in METIN_UZANTI or u == '.parquet' or u == ''  # uzantısız dosyalar düz metin sayılır


# İş parçacıkları için global durum (fork ile paylaşılır)
G_GRAM = None
G_ILK = None
G_N = 8
G_SUTUN = 'text'


def dosya_tara(yol):
    sonuc = {'dosya': yol, 'belge': 0, 'sozcuk': 0, 'eslesme': [], 'hata': None}
    try:
        for konum, metin in belgeler(yol, G_SUTUN):
            s = normallestir(metin)
            sonuc['belge'] += 1
            sonuc['sozcuk'] += len(s)
            for i in range(len(s) - G_N + 1):
                if s[i] not in G_ILK:
                    continue
                g = ' '.join(s[i:i + G_N])
                if g in G_GRAM:
                    sonuc['eslesme'].append((konum, g))
    except Exception as e:  # okunamayan dosya raporda gösterilir
        sonuc['hata'] = f'{type(e).__name__}: {e}'
    return sonuc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--eval', nargs='+', required=True, help='Değerlendirme JSONL dosyaları')
    ap.add_argument('--veri', nargs='+', required=True, help='Eğitim verisi dosya/klasörleri')
    ap.add_argument('--n', type=int, default=8)
    ap.add_argument('--esik', type=int, default=1, help='Bir soruyu sızmış saymak için gereken en az ortak n-gram')
    ap.add_argument('--sutun', default='text', help='Parquet metin sütunu (yoksa tüm sütunlar)')
    ap.add_argument('--is-parcacigi', type=int, default=1)
    ap.add_argument('--haric', nargs='*', default=[], help='Yolunda bu parçalardan biri geçen dosyaları atla')
    ap.add_argument('--rapor', default='sizinti_raporu.json')
    ap.add_argument('--temiz-cikti', help='Sızmamış soruları bu dosyaya yaz')
    a = ap.parse_args()

    global G_GRAM, G_ILK, G_N, G_SUTUN
    kayitlar, gram_sahip, soru_gram = eval_yukle(a.eval, a.n)
    G_GRAM, G_N, G_SUTUN = gram_sahip, a.n, a.sutun
    G_ILK = {g.split(' ', 1)[0] for g in gram_sahip}
    print(f'{len(kayitlar)} soru, {len(gram_sahip)} farklı {a.n}-gram', file=sys.stderr)

    hepsi = list(dosyalari_bul(a.veri, a.haric))
    dosyalar = [d for d in hepsi if desteklenir(d)]
    atlanan = [d for d in hepsi if not desteklenir(d)]
    t0 = time.time()
    if a.is_parcacigi > 1:
        with Pool(a.is_parcacigi) as p:
            sonuclar = list(p.imap_unordered(dosya_tara, dosyalar))
    else:
        sonuclar = [dosya_tara(d) for d in dosyalar]

    soru_eslesme = defaultdict(list)
    for s in sonuclar:
        for konum, g in s['eslesme']:
            for sid in gram_sahip[g]:
                soru_eslesme[sid].append({'dosya': s['dosya'], 'konum': konum, 'ngram': g})

    sizan = {}
    for sid, liste in soru_eslesme.items():
        farkli = {e['ngram'] for e in liste}
        if len(farkli) >= a.esik:
            sizan[sid] = {'ortak_ngram': len(farkli), 'soru_ngram': soru_gram[sid],
                          'oran': round(len(farkli) / max(1, soru_gram[sid]), 4), 'ornekler': liste[:5]}

    alan_say = defaultdict(lambda: [0, 0])
    for r in kayitlar:
        alan_say[r.get('alan', '?')][0] += 1
        if r['id'] in sizan:
            alan_say[r.get('alan', '?')][1] += 1

    rapor = {
        'n': a.n, 'esik': a.esik,
        'eval_dosyalari': a.eval, 'soru_sayisi': len(kayitlar), 'farkli_ngram': len(gram_sahip),
        'taranan_dosya': len(dosyalar),
        'taranan_belge': sum(s['belge'] for s in sonuclar),
        'taranan_sozcuk': sum(s['sozcuk'] for s in sonuclar),
        'sure_sn': round(time.time() - t0, 1),
        'okunamayan': [{'dosya': s['dosya'], 'hata': s['hata']} for s in sonuclar if s['hata']],
        'desteklenmeyen_atlanan': atlanan[:200], 'haric': a.haric,
        'alan_bazinda': {k: {'soru': v[0], 'sizan': v[1]} for k, v in alan_say.items()},
        'sizan_sorular': sizan,
        'dosya_ozeti': [{'dosya': s['dosya'], 'belge': s['belge'], 'sozcuk': s['sozcuk'], 'eslesme': len(s['eslesme'])}
                        for s in sorted(sonuclar, key=lambda x: x['dosya'])],
    }
    with open(a.rapor, 'w', encoding='utf-8') as f:
        json.dump(rapor, f, ensure_ascii=False, indent=1)
    if a.temiz_cikti:
        with open(a.temiz_cikti, 'w', encoding='utf-8') as f:
            for r in kayitlar:
                if r['id'] not in sizan:
                    f.write(json.dumps(r, ensure_ascii=False) + '\n')

    print(f"Taranan: {rapor['taranan_dosya']} dosya, {rapor['taranan_belge']} belge, "
          f"{rapor['taranan_sozcuk']:,} sözcük, {rapor['sure_sn']} sn")
    for k, v in rapor['alan_bazinda'].items():
        print(f'  {k}: {v["sizan"]}/{v["soru"]} soru sızmış')
    if rapor['okunamayan']:
        print(f"  Okunamayan dosya: {len(rapor['okunamayan'])} (rapora bakın)")
    print(f'Rapor: {a.rapor}')


if __name__ == '__main__':
    main()
