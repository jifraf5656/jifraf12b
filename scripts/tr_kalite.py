"""Türkçe kalite süzgeci (C3): iki bedava sinyal, TR havuzlarına uygulama, temiz token ölçümü.

Sinyal 1 (ANA, Gemma'dan bağımsız): fastText "HQ'ya girdi mi" = FineWeb2-HQ tur_Latn (pozitif) vs
  ham FineWeb-2 tur_Latn (negatif, ~%90'ı HQ dışı). XLM-R süzgecini ucuzca taklit eder; Cosmos/FinePDFs'e uygulanır.
Sinyal 2 (KARANTİNA): BILGE-Wiki-Tr-Plus quality_score/topic ile fastText. Etiketçi model belirsiz (Gemma olabilir)
  -> yalnız ölçüm/rapor; BİLGE yazılı doğrulayana kadar süzgeçte KULLANILMAZ.
Ayrıca: kural süzgeci (quality.filter_reasons) ve kural puanı (quality_score.score) karşılaştırma için.

Kesilirse aynı --cikti ile yeniden çalıştır: toplanmış jsonl'ler kaldığı yerden sürer, eğitilmiş modeller atlanır.
Yerel prova: --yerel ad=dosya.jsonl (ör. hq=a.jsonl ham=b.jsonl cosmos=c.jsonl pdf=d.jsonl wiki=e.jsonl).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from jdata.normalize import tr_lower            # noqa: E402
from jdata.quality import filter_reasons        # noqa: E402
from jdata.quality_score import score as kural_puan  # noqa: E402

KAYNAK = {  # ad: (hf yolu, config, örnek sayısı varsayılanı)
    "hq": ("epfml/FineWeb2-HQ", "tur_Latn"),
    "ham": ("HuggingFaceFW/fineweb-2", "tur_Latn"),
    "cosmos": ("ytu-ce-cosmos/Cosmos-Turkish-Corpus-v1.0", None),
    "pdf": ("HuggingFaceFW/finepdfs", "tur_Latn"),
}
HAVUZ_TOKEN = {"hq": 3.3e9, "cosmos": 0.4e9, "pdf": 0.4e9}   # 10B karışımdaki tahmini TR token (veri_tarama.md)
WIKI_REPO, WIKI_DOSYA = "BILGEM-AI/BILGE-Wiki-Tr-Plus", "turkish_wikipedia_labeled.jsonl"
MAX_SAKLA = 30_000     # jsonl'de saklanan karakter (bayt sayısı tam metinden)
_WS = re.compile(r"\s+")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- toplama
def _metin(row: dict) -> str:
    for k in ("text", "content", "metin"):
        if isinstance(row.get(k), str):
            return row[k]
    return ""


def topla(ad: str, n: int, out: Path, yerel: dict) -> Path:
    yol = out / "ham" / f"{ad}.jsonl"
    yol.parent.mkdir(parents=True, exist_ok=True)
    var = sum(1 for _ in open(yol, encoding="utf-8")) if yol.exists() else 0
    if var >= n:
        log(f"{ad}: {var} belge hazır, atlandı")
        return yol
    if ad in yerel:
        kaynak = (json.loads(l) for l in open(yerel[ad], encoding="utf-8"))
    else:
        from datasets import load_dataset
        path, cfg = KAYNAK[ad]
        ds = load_dataset(path, cfg, split="train", streaming=True)
        ds = ds.shuffle(seed=0, buffer_size=10_000)
        kaynak = iter(ds)
    t0, yaz = time.time(), 0
    with open(yol, "a", encoding="utf-8") as f:
        for i, row in enumerate(kaynak):
            if i < var:
                continue
            if var + yaz >= n:
                break
            t = _metin(row)
            if not t.strip():
                continue
            f.write(json.dumps({"id": str(row.get("id", f"{ad}-{i}")), "nbayt": len(t.encode("utf-8")),
                                "text": t[:MAX_SAKLA]}, ensure_ascii=False) + "\n")
            yaz += 1
            if yaz % 10_000 == 0:
                f.flush()
                log(f"{ad}: {var + yaz}/{n} ({time.time() - t0:.0f} s)")
    log(f"{ad}: {var + yaz} belge")
    return yol


def oku(yol: Path) -> list[dict]:
    return [json.loads(l) for l in open(yol, encoding="utf-8")]


# ---------------------------------------------------------------- fastText yardımcıları
def hazirla(t: str) -> str:
    """Küçük harf (Türkçe), tek satır; baş 1000 + orta 1000 karakter (PDF başlık/içindekiler yanlılığını kırar)."""
    t = _WS.sub(" ", tr_lower(t)).strip()
    if len(t) > 2000:
        m = len(t) // 2
        t = t[:1000] + " " + t[m - 500:m + 500]
    return t


def ft_yukle():
    import fasttext
    fasttext.FastText.eprint = lambda *a, **k: None
    return fasttext


def tahmin(m, metinler: list[str], k: int = -1) -> list[dict]:
    """numpy 2 ile bozuk model.predict yerine düşük seviye çağrı."""
    out = []
    for t in metinler:
        r = m.f.predict(t + "\n", k, 0.0, "strict")
        out.append({lab.replace("__label__", ""): p for p, lab in r})
    return out


def auc(y: np.ndarray, s: np.ndarray) -> float:
    r = np.argsort(np.argsort(s)) + 1
    n1, n0 = y.sum(), len(y) - y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / max(1, n1 * n0))


def spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3:
        return float("nan")
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def egit(ft, satirlar: list[str], yol: Path, **kw):
    tr = yol.with_suffix(".train.txt")
    with open(tr, "w", encoding="utf-8") as f:
        f.write("\n".join(satirlar) + "\n")
    p = dict(epoch=5, lr=0.1, wordNgrams=2, dim=64, minCount=3, bucket=500_000, thread=os.cpu_count() or 4, verbose=0)
    p.update(kw)
    m = ft.train_supervised(input=str(tr), **p)
    try:
        m.quantize(input=str(tr), retrain=True, cutoff=200_000, qnorm=True)
    except Exception as e:  # nicemleme başarısızsa tam model kalır
        log("nicemleme atlandı:", e)
    m.save_model(str(yol))
    tr.unlink()
    return m


# ---------------------------------------------------------------- sinyal 1: HQ mu
def model_hq(ft, hq: list[dict], ham: list[dict], out: Path) -> tuple[object, dict]:
    yol = out / "model_hq.ftz"
    hq_id = {d["id"] for d in hq}
    ham = [d for d in ham if d["id"] not in hq_id]
    rng = random.Random(0)
    veri = [(1, hazirla(d["text"])) for d in hq] + [(0, hazirla(d["text"])) for d in ham]
    rng.shuffle(veri)
    nt = int(len(veri) * 0.9)
    egitim, test = veri[:nt], veri[nt:]
    if yol.exists():
        m = ft.load_model(str(yol))
    else:
        m = egit(ft, [f"__label__{'hq' if y else 'ham'} {t}" for y, t in egitim], yol)
    p = np.array([r.get("hq", 0.0) for r in tahmin(m, [t for _, t in test])])
    y = np.array([y for y, _ in test])
    rap = {"n_hq": len(hq), "n_ham_hq_disi": len(ham), "test_n": len(test), "test_auc": auc(y, p),
           "not": "ham negatiflerin ~%10'u aslında HQ'da olabilir (etiket gürültüsü), AUC tavanı <1"}
    log("model_hq:", rap)
    return m, rap


# ---------------------------------------------------------------- sinyal 2: Wiki-Tr-Plus (karantina)
def _bul(row: dict, adlar) -> object:
    for k in adlar:
        if k in row:
            return row[k]
    for v in row.values():
        if isinstance(v, dict):
            r = _bul(v, adlar)
            if r is not None:
                return r
    return None


def wiki_oku(yol: Path, n_max: int) -> list[dict]:
    out = []
    with open(yol, encoding="utf-8") as f:
        for i, l in enumerate(f):
            if i == 0:
                log("wiki ilk satır anahtarları:", list(json.loads(l).keys()))
            row = json.loads(l)
            t = _bul(row, ("text", "content", "metin"))
            q = _bul(row, ("quality_score",))
            if not isinstance(t, str) or q is None:
                continue
            try:
                q = float(q)
            except (TypeError, ValueError):
                continue
            out.append({"text": t[:MAX_SAKLA], "q": q, "topic": str(_bul(row, ("topic",)) or "yok"),
                        "len": len(t)})
            if len(out) >= n_max:
                break
    return out


def _etiket(t: str) -> str:
    return re.sub(r"\W+", "_", t)


def model_wiki(ft, wiki: list[dict], out: Path) -> tuple[object | None, object | None, dict]:
    q = np.array([d["q"] for d in wiki])
    ln = np.log1p([d["len"] for d in wiki])
    sayim = Counter(round(x, 2) for x in q)
    rap = {"n": len(wiki), "q_ozet": {k: float(v) for k, v in zip(
        ("min", "p10", "p25", "p50", "p75", "p90", "max"), np.percentile(q, [0, 10, 25, 50, 75, 90, 100]))},
        "q_farkli_deger": len(sayim), "q_en_sik": sayim.most_common(12),
        "spearman_q_uzunluk": spearman(q, ln),
        "topic_en_sik": Counter(d["topic"] for d in wiki).most_common(40)}
    log("wiki etiket özeti:", {k: rap[k] for k in ("n", "q_ozet", "q_farkli_deger", "spearman_q_uzunluk")})
    # üç kova: tertiller (ayrık puanda eşitler aynı kovaya düşer)
    t1, t2 = np.percentile(q, [33.3, 66.7])
    kova = np.where(q <= t1, 0, np.where(q <= t2, 1, 2))
    if len(set(kova.tolist())) < 2:
        rap["uyari"] = "quality_score tek değerli, model eğitilmedi"
        return None, None, rap
    rap["kova_esik"] = [float(t1), float(t2)]
    rng = random.Random(1)
    idx = list(range(len(wiki)))
    rng.shuffle(idx)
    nt = int(len(idx) * 0.9)
    tr_i, te_i = idx[:nt], idx[nt:]
    yol = out / "model_wiki_kalite.ftz"
    m = ft.load_model(str(yol)) if yol.exists() else egit(
        ft, [f"__label__k{kova[i]} {hazirla(wiki[i]['text'])}" for i in tr_i], yol)
    pr = tahmin(m, [hazirla(wiki[i]["text"]) for i in te_i])
    beklenen = np.array([r.get("k1", 0) + 2 * r.get("k2", 0) for r in pr])
    rap["test_spearman_model_q"] = spearman(beklenen, q[te_i])
    rap["test_spearman_uzunluk_q"] = spearman(ln[te_i], q[te_i])
    rap["test_dogruluk"] = float(np.mean([max(r, key=r.get) == f"k{kova[i]}" for r, i in zip(pr, te_i)]))
    # konu modeli (karışım raporu için)
    ust = {t for t, _ in Counter(d["topic"] for d in wiki).most_common(30)}
    yol_t = out / "model_wiki_konu.ftz"
    mt = ft.load_model(str(yol_t)) if yol_t.exists() else egit(
        ft, ["__label__" + _etiket(wiki[i]["topic"] if wiki[i]["topic"] in ust else "diger") + " "
             + hazirla(wiki[i]["text"]) for i in tr_i], yol_t, epoch=3)
    log("model_wiki:", {k: rap[k] for k in ("test_spearman_model_q", "test_spearman_uzunluk_q", "test_dogruluk")})
    return m, mt, rap


# ---------------------------------------------------------------- uygulama ve ölçüm
def puanla(ad: str, docs: list[dict], m_hq, m_w, m_t, out: Path) -> dict:
    import pandas as pd
    hz = [hazirla(d["text"]) for d in docs]
    p_hq = [r.get("hq", 0.0) for r in tahmin(m_hq, hz)]
    w = [r.get("k1", 0) + 2 * r.get("k2", 0) for r in tahmin(m_w, hz)] if m_w else [np.nan] * len(docs)
    konu = [max(r, key=r.get) if r else "" for r in tahmin(m_t, hz, 1)] if m_t else [""] * len(docs)
    kural = [kural_puan(d["text"], "tr") for d in docs]
    gec = [not filter_reasons(d["text"], "tr") for d in docs]
    df = pd.DataFrame({"id": [d["id"] for d in docs], "nbayt": [d["nbayt"] for d in docs], "p_hq": p_hq,
                       "wiki_q": w, "konu": konu, "kural_puan": kural, "kural_gecti": gec})
    df.to_parquet(out / f"puan_{ad}.parquet", index=False)
    return df


def olc(puanlar: dict, bayt_token: float) -> dict:
    hq = puanlar["hq"]
    # HQ'nun %95'ini tutan eşik: "HQ çıtası" (diğer kaynaklar bu çıtaya göre ölçülür)
    cita = {f"hq_tut_{k}": float(np.percentile(hq.p_hq, 100 - k)) for k in (95, 90, 80, 70)}
    rap = {"esikler": cita, "kaynak": {}}
    for ad, df in puanlar.items():
        g = df[df.kural_gecti]
        r = {"n": len(df), "kural_gecme": float(df.kural_gecti.mean()),
             "tahmini_token_orneklem": float(df.nbayt.sum() / bayt_token),
             "p_hq_yuzdelik": {str(k): float(v) for k, v in zip((10, 25, 50, 75, 90),
                                                                 np.percentile(df.p_hq, [10, 25, 50, 75, 90]))},
             "spearman_phq_kural": spearman(df.p_hq, df.kural_puan),
             "spearman_phq_wiki": spearman(df.p_hq, df.wiki_q) if df.wiki_q.notna().all() else None,
             "spearman_phq_uzunluk": spearman(df.p_hq, np.log1p(df.nbayt))}
        # kural geçenler içinde: alt %k atılırsa kalan token payı
        tut = {}
        for k in (5, 10, 20, 30):
            e = np.percentile(g.p_hq, k) if len(g) else 0
            tut[f"alt{k}_at_token_payi"] = float(g[g.p_hq >= e].nbayt.sum() / max(1, df.nbayt.sum()))
        for c, e in cita.items():
            tut[f"{c}_ustu_token_payi"] = float(g[g.p_hq >= e].nbayt.sum() / max(1, df.nbayt.sum()))
        r["tutulan"] = tut
        if ad in HAVUZ_TOKEN:
            r["havuz_token"] = HAVUZ_TOKEN[ad]
            r["havuz_temiz_token_hq_tut_95"] = HAVUZ_TOKEN[ad] * tut["hq_tut_95_ustu_token_payi"]
        if "konu" in df and df.konu.str.len().sum():
            r["konu_tum"] = df.konu.value_counts(normalize=True).head(12).round(3).to_dict()
            if len(g):
                at = g[g.p_hq < np.percentile(g.p_hq, 20)]
                r["konu_atilan_alt20"] = at.konu.value_counts(normalize=True).head(12).round(3).to_dict()
        rap["kaynak"][ad] = r
    return rap


def ornekler(puanlar: dict, docs: dict, out: Path, n: int = 12) -> None:
    rng = random.Random(2)
    satir = ["# Örnekler (ilk 500 karakter)\n"]
    kor = []
    for ad in ("cosmos", "pdf", "hq"):
        if ad not in puanlar:
            continue
        df = puanlar[ad].reset_index(drop=True)
        g = df[df.kural_gecti]
        if not len(g):
            continue
        e20 = np.percentile(g.p_hq, 20)
        for etiket, alt in (("EN_DUSUK", g.nsmallest(n, "p_hq")), ("RASTGELE_TUTULAN", g[g.p_hq >= e20].sample(
                min(n, int((g.p_hq >= e20).sum())), random_state=0))):
            satir.append(f"\n## {ad} {etiket}\n")
            for i, r in alt.iterrows():
                t = docs[ad][i]["text"][:500].replace("\n", " ")
                satir.append(f"- p_hq={r.p_hq:.3f} kural={r.kural_puan:.2f} konu={r.konu}: {t}\n")
        # kör denetim: atılan alt %20'den 30 + tutulandan 30, karışık
        at = g[g.p_hq < e20].sample(min(30, int((g.p_hq < e20).sum())), random_state=1)
        tu = g[g.p_hq >= e20].sample(min(30, int((g.p_hq >= e20).sum())), random_state=1)
        for k, alt in (("at", at), ("tut", tu)):
            for i, _ in alt.iterrows():
                kor.append({"kaynak": ad, "karar": k, "text": docs[ad][i]["text"][:700]})
    (out / "ornekler.md").write_text("".join(satir), encoding="utf-8")
    rng.shuffle(kor)
    with open(out / "kor_denetim.jsonl", "w", encoding="utf-8") as f:
        for j, d in enumerate(kor):
            f.write(json.dumps({"no": j, "kaynak": d["kaynak"], "text": d["text"]}, ensure_ascii=False) + "\n")
    json.dump([{"no": j, "karar": d["karar"]} for j, d in enumerate(kor)], open(out / "kor_anahtar.json", "w"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cikti", default="/kaggle/working/tr_kalite")
    ap.add_argument("--n-hq", type=int, default=150_000)
    ap.add_argument("--n-ham", type=int, default=150_000)
    ap.add_argument("--n-cosmos", type=int, default=60_000)
    ap.add_argument("--n-pdf", type=int, default=20_000)
    ap.add_argument("--n-wiki", type=int, default=700_000)
    ap.add_argument("--bayt-token", type=float, default=3.9)
    ap.add_argument("--yerel", nargs="*", default=[], help="ad=yol.jsonl (prova)")
    ap.add_argument("--wiki-yok", action="store_true")
    a = ap.parse_args()
    out = Path(a.cikti)
    out.mkdir(parents=True, exist_ok=True)
    yerel = dict(x.split("=", 1) for x in a.yerel)
    ft = ft_yukle()
    ozet = {"tarih": time.strftime("%Y-%m-%d %H:%M"), "arg": vars(a)}

    docs = {ad: oku(topla(ad, n, out, yerel)) for ad, n in
            (("hq", a.n_hq), ("ham", a.n_ham), ("cosmos", a.n_cosmos), ("pdf", a.n_pdf))}
    m_hq, ozet["model_hq"] = model_hq(ft, docs["hq"], docs["ham"], out)

    m_w = m_t = None
    if not a.wiki_yok:
        try:
            if "wiki" in yerel:
                wy = Path(yerel["wiki"])
            else:
                from huggingface_hub import hf_hub_download
                wy = Path(hf_hub_download(WIKI_REPO, WIKI_DOSYA, repo_type="dataset", local_dir="/tmp/wiki"))
            wiki = wiki_oku(wy, a.n_wiki)
            m_w, m_t, ozet["model_wiki"] = model_wiki(ft, wiki, out)
            ozet["model_wiki"]["durum"] = "KARANTİNA: etiketçi model belirsiz, süzgeçte kullanılmaz"
            del wiki
        except Exception as e:
            log("wiki adımı başarısız (ana sinyal etkilenmez):", repr(e))
            ozet["model_wiki"] = {"hata": repr(e)}
    json.dump(ozet, open(out / "ozet.json", "w"), ensure_ascii=False, indent=1, default=str)

    puanlar = {ad: puanla(ad, d, m_hq, m_w, m_t, out) for ad, d in docs.items()}
    ozet["olcum"] = olc(puanlar, a.bayt_token)
    ornekler(puanlar, docs, out)
    json.dump(ozet, open(out / "ozet.json", "w"), ensure_ascii=False, indent=1, default=str)
    for ad, r in ozet["olcum"]["kaynak"].items():
        log(ad, "kural_gecme", round(r["kural_gecme"], 3), "tutulan", {k: round(v, 3) for k, v in r["tutulan"].items()})
    log("BİTTİ", out)


if __name__ == "__main__":
    main()
