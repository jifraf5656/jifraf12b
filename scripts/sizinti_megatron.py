"""Sınav seti 8-gram sızıntı denetimi, Megatron .bin/.idx (uint16 token) eğitim verisine karşı.
degerlendirme/sinav_tr/sizinti_denetimi.py ile aynı normalleştirme ve n-gram kuralı; tek fark eğitim verisi token
olduğundan belgeler sentencepiece ile metne çözülür (eğitimde görülen metnin ta kendisi).
Kullanım: python sizinti_megatron.py --eval tum_sorular.jsonl --veri DIR [DIR ...] --tok tok_64k.model \
    --rapor sizinti_raporu.json --temiz-cikti temiz.jsonl [--esik 1] [--n 8] [--is 4] [--parca 20000]
  DIR: içinde *.idx/*.bin olan klasörler (özyinelemeli). Her .idx bir kaynak (tr_web_hq, en_edu, ... ve _val)."""
import argparse, json, os, struct, sys, time
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

_B = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_B, os.path.join(os.path.dirname(_B), "degerlendirme", "sinav_tr")]
from sizinti_denetimi import eval_yukle, normallestir  # noqa: E402  (aynı kural)

MAGIC = b"MMIDIDX\x00\x00"
G = {}


def idx_oku(onek):
    with open(onek + ".idx", "rb") as f:
        assert f.read(9) == MAGIC, onek
        f.read(8); f.read(1)
        n = struct.unpack("<Q", f.read(8))[0]; f.read(8)
        boy = np.frombuffer(f.read(4 * n), dtype=np.int32).copy()
        ptr = np.frombuffer(f.read(8 * n), dtype=np.int64).copy()
    return boy, ptr


def _baslat(tok, gram, ilk, n, sep):
    import sentencepiece as spm
    G.update(sp=spm.SentencePieceProcessor(model_file=tok), gram=gram, ilk=ilk, n=n, sep=sep)


def parca_tara(is_):
    onek, bas, son = is_
    boy, ptr = idx_oku(onek)
    b = np.memmap(onek + ".bin", dtype=np.uint16, mode="r")
    sp, gram, ilk, n, sep = G["sp"], G["gram"], G["ilk"], G["n"], G["sep"]
    es, soz, tok = [], 0, 0
    for j in range(bas, son):
        ids = [int(t) for t in b[ptr[j] // 2: ptr[j] // 2 + boy[j]] if t != sep]
        tok += len(ids)
        s = normallestir(sp.decode(ids))
        soz += len(s)
        for i in range(len(s) - n + 1):
            if s[i] in ilk:
                g = " ".join(s[i:i + n])
                if g in gram:
                    es.append((os.path.basename(onek), j, g))
    return onek, son - bas, tok, soz, es


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", nargs="+", required=True); ap.add_argument("--veri", nargs="+", required=True)
    ap.add_argument("--tok", required=True); ap.add_argument("--n", type=int, default=8); ap.add_argument("--esik", type=int, default=1)
    ap.add_argument("--is", dest="is_", type=int, default=os.cpu_count() or 4); ap.add_argument("--parca", type=int, default=20000)
    ap.add_argument("--rapor", default="sizinti_raporu.json"); ap.add_argument("--temiz-cikti", default=None)
    a = ap.parse_args()
    kayitlar, gram_sahip, soru_gram = eval_yukle(a.eval, a.n)
    gram = set(gram_sahip); ilk = {g.split(" ", 1)[0] for g in gram}
    print(f"[sizinti] {len(kayitlar)} soru, {len(gram)} farklı {a.n}-gram", flush=True)
    onekler = sorted({os.path.join(r, f[:-4]) for v in a.veri for r, _, fs in os.walk(v, followlinks=True)
                      for f in fs if f.endswith(".idx") and os.path.exists(os.path.join(r, f[:-4] + ".bin"))})
    print("[sizinti] kaynaklar:", onekler, flush=True)
    assert onekler, "hiç .idx/.bin yok"
    isler = []
    for o in onekler:
        N = len(idx_oku(o)[0])
        isler += [(o, s, min(N, s + a.parca)) for s in range(0, N, a.parca)]
    import sentencepiece as spm
    sep = spm.SentencePieceProcessor(model_file=a.tok).bos_id()
    t0 = time.time()
    ozet = defaultdict(lambda: {"belge": 0, "token": 0, "sozcuk": 0, "eslesme": 0})
    esler = []
    with Pool(a.is_, initializer=_baslat, initargs=(a.tok, gram, ilk, a.n, sep)) as p:
        for k, (o, nb, nt, ns, es) in enumerate(p.imap_unordered(parca_tara, isler), 1):
            z = ozet[os.path.basename(o)]
            z["belge"] += nb; z["token"] += nt; z["sozcuk"] += ns; z["eslesme"] += len(es)
            esler += es
            if k % 50 == 0 or k == len(isler):
                tt = sum(v["token"] for v in ozet.values())
                print(f"[sizinti] {k}/{len(isler)} parça, {tt/1e9:.2f}B token, eşleşme {len(esler)}, "
                      f"{time.time()-t0:.0f} sn", flush=True)
    soru_es = defaultdict(list)
    for kay, j, g in esler:
        for sid in gram_sahip[g]:
            soru_es[sid].append({"kaynak": kay, "belge": j, "ngram": g})
    sizan = {}
    for sid, l in soru_es.items():
        f = {e["ngram"] for e in l}
        if len(f) >= a.esik:
            sizan[sid] = {"ortak_ngram": len(f), "soru_ngram": soru_gram[sid], "oran": round(len(f) / max(1, soru_gram[sid]), 4),
                          "belge_sayisi": len({(e["kaynak"], e["belge"]) for e in l}), "ornekler": l[:5]}
    alan = defaultdict(lambda: {"soru": 0, "sizan": 0})
    for r in kayitlar:
        alan[r.get("alan", "?")]["soru"] += 1
        alan[r.get("alan", "?")]["sizan"] += r["id"] in sizan
    rapor = {"n": a.n, "esik": a.esik, "soru_sayisi": len(kayitlar), "farkli_ngram": len(gram),
             "sure_sn": round(time.time() - t0), "kaynaklar": dict(ozet), "alan_bazinda": dict(alan), "sizan_sorular": sizan}
    json.dump(rapor, open(a.rapor, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    if a.temiz_cikti:
        with open(a.temiz_cikti, "w", encoding="utf-8") as f:
            for r in kayitlar:
                if r["id"] not in sizan:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("[sizinti] kaynaklar:", json.dumps(dict(ozet)), flush=True)
    print("[sizinti] alan:", json.dumps(dict(alan), ensure_ascii=False), "| sızan:", sorted(sizan), flush=True)


if __name__ == "__main__":
    main()
