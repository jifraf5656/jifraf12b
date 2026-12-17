"""sinav_tr (400 soru x 4 seçenek) -> MaxText eval toplu dosyası (npz), satır başına seçenek log-olasılığı için.

Ölçü scripts/sinav_tr.py / eq1a.secenek_puan ile aynı:
  bağlam = (f"Metin: {pasaj}\\n" varsa) + f"Soru: {soru}\\nCevap:", seçenek = " " + metin (HF: add_special_tokens=False),
  dizi = [<|endoftext|>] + tok(bağlam) + tok(seçenek); bağlam + en uzun seçenek > azami ise bağlamın sonu tutulur
  (eq1a ile aynı kesme). Seçeneğin puanı, seçenek tokenlarının log-olasılık toplamı.
  acc: toplam log-olasılığın argmax'ı; acc_bayt: toplam / seçeneğin UTF-8 baytı.

Her (soru, seçenek) bir satırdır: inputs = dizi[:-1], targets = dizi[1:]; yalnız seçenek tokenlarını tahmin eden konumlarda
targets_segmentation=1. Satırlar --toplu katına boş satırla tamamlanır (soru=-1).
MaxText yaması (maxtext_uzun_yama.py) satır başına NLL'yi en çok K seçenek konumunda hesaplar; K burada belirlenir.

  python sinav_npz.py --tok Qwen/Qwen3-30B-A3B-Base --sorular tum_sorular.jsonl --satir 2048 --toplu 32 --out sinav.npz
  python sinav_npz.py ... --temiz temiz.jsonl     # sızıntı denetiminden geçen soru kimlikleri (isteğe bağlı)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HARF = "ABCD"


def sorular_oku(p: str) -> list[dict]:
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def baglam_sec(r: dict) -> tuple[str, list[str]]:
    bag = (f"Metin: {r['pasaj']}\n" if r.get("pasaj") else "") + f"Soru: {r['soru']}\nCevap:"
    return bag, [" " + str(r["secenekler"][h]) for h in HARF]


def olustur(tok, sorular: list[dict], satir: int, toplu: int, azami: int = 1000, temiz: set | None = None) -> dict:
    sep = tok.convert_tokens_to_ids("<|endoftext|>")
    kod = lambda s: tok(s, add_special_tokens=False)["input_ids"]  # noqa: E731
    satirlar, soru_i, sec_i, bayt = [], [], [], []
    kesilen = 0
    for qi, r in enumerate(sorular):
        bag, secs = baglam_sec(r)
        c = [sep] + kod(bag)
        sid = [kod(s) for s in secs]
        uz = max(len(s) for s in sid)
        if len(c) + uz > azami:
            c = [sep] + c[-(azami - uz - 1):]
            kesilen += 1
        for si, (ids, s) in enumerate(zip(sid, secs)):
            assert ids, (r.get("id"), s)
            satirlar.append((c, ids))
            soru_i.append(qi); sec_i.append(si); bayt.append(len(s.encode("utf-8")))
    en_uzun = max(len(ids) for _, ids in satirlar)
    K = 16
    while K < en_uzun:
        K *= 2
    R = -(-len(satirlar) // toplu) * toplu
    z = lambda: np.zeros((R, satir), dtype=np.int32)  # noqa: E731
    x, y, xs, ys, xp = z(), z(), z(), z(), z()
    for r, (c, ids) in enumerate(satirlar):
        d = c + ids
        n = len(d) - 1
        assert n <= satir, (n, satir)
        x[r, :n] = d[:-1]
        y[r, :n] = d[1:]
        xs[r, :n] = 1
        xp[r, :n] = np.arange(n)
        ys[r, len(c) - 1:len(c) - 1 + len(ids)] = 1      # yalnız seçenek tokenlarını tahmin eden konumlar
        assert ys[r].sum() == len(ids)
    pad = R - len(satirlar)
    dogru = np.array([HARF.index(r["dogru"]) for r in sorular], dtype=np.int8)
    alan = np.array([r.get("alan", "?") for r in sorular])
    tm = np.array([(temiz is None) or (r.get("id") in temiz) for r in sorular])
    meta = {"soru": len(sorular), "satir_n": len(satirlar), "dolgu": pad, "satir": satir, "toplu": toplu, "azami": azami,
            "K": K, "en_uzun_secenek": en_uzun, "kesilen_baglam": kesilen, "temiz_n": int(tm.sum()),
            "temiz_listesi": temiz is not None}
    return {"inputs": x, "targets": y, "inputs_segmentation": xs, "targets_segmentation": ys, "inputs_position": xp,
            "targets_position": xp.copy(),
            "soru": np.array(soru_i + [-1] * pad, dtype=np.int32), "secenek": np.array(sec_i + [-1] * pad, dtype=np.int8),
            "bayt": np.array(bayt + [1] * pad, dtype=np.int32), "dogru": dogru, "alan": alan, "temiz": tm,
            "K": np.int32(K), "meta": np.array(json.dumps(meta, ensure_ascii=False))}


def puanla(nll: np.ndarray, d) -> dict:
    """Satır başına NLL (seçenek tokenları toplamı) -> doğruluklar. MaxText yaması ve testler bunu kullanır."""
    soru, sec, bayt = np.asarray(d["soru"]), np.asarray(d["secenek"]), np.asarray(d["bayt"])
    Q = len(d["dogru"])
    lp = np.full((Q, 4), -np.inf)
    lpb = np.full((Q, 4), -np.inf)
    g = soru >= 0
    lp[soru[g], sec[g]] = -nll[g]
    lpb[soru[g], sec[g]] = -nll[g] / bayt[g]
    dogru = np.asarray(d["dogru"])
    acc = lp.argmax(1) == dogru
    accb = lpb.argmax(1) == dogru
    alan = np.asarray(d["alan"]).astype(str)
    tm = np.asarray(d["temiz"]).astype(bool)
    out = {"acc": round(float(acc.mean()), 4), "acc_bayt": round(float(accb.mean()), 4), "n": int(Q)}
    if not tm.all():
        out["temiz"] = {"acc": round(float(acc[tm].mean()), 4), "acc_bayt": round(float(accb[tm].mean()), 4),
                        "n": int(tm.sum())}
    out["alan"] = {a: {"acc": round(float(acc[alan == a].mean()), 4), "acc_bayt": round(float(accb[alan == a].mean()), 4),
                       "n": int((alan == a).sum())} for a in sorted(set(alan.tolist()))}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", required=True)
    ap.add_argument("--sorular", required=True)
    ap.add_argument("--temiz", default=None, help="sızıntısız soru kimlikleri (jsonl, 'id' alanı)")
    ap.add_argument("--satir", type=int, default=2048)
    ap.add_argument("--toplu", type=int, required=True, help="küresel eval toplu boyu (çip x eval pdb)")
    ap.add_argument("--azami", type=int, default=1000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tok)
    temiz = None
    if a.temiz and Path(a.temiz).exists():
        temiz = {json.loads(l)["id"] for l in open(a.temiz, encoding="utf-8") if l.strip()}
    d = olustur(tok, sorular_oku(a.sorular), a.satir, a.toplu, a.azami, temiz)
    np.savez_compressed(a.out, **d)
    print(json.loads(str(d["meta"])), flush=True)


if __name__ == "__main__":
    main()
