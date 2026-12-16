"""TR bpb ölçüm seti -> MaxText eval toplu dosyası (npz).

reap_qwen3.py / eq0.kayan_olc ile birebir aynı ölçü: belgeler [<|endoftext|>] + belge tokenları olarak akışa eklenir,
kayan pencere 1024 / adım 512, ilk pencere dışında yalnız ikinci yarı sayılır, ayraç tahminleri sayılmaz,
bpb = nll toplamı / ln2 / belgelerin UTF-8 bayt toplamı.

Her pencere MaxText'te bir satırdır (max_target_length satır boyu; pencere sonrası dolgu, segment 0).
Sayılan konumlar targets_segmentation=1, sayılmayan gerçek konumlar 0 (dikkat inputs_segmentation=1 ile görülür).
Satır sayısı --toplu'nun katına tamamlanır (boş satırlar hiçbir şey saymaz).

  python eval_tr.py --tok Qwen/Qwen3-30B-A3B-Base --eval tr_alt14.jsonl --satir 2048 --toplu 32 --out eval_tr.npz
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np



# reap_qwen3.py'deki iki işlevin torch'suz kopyası (TPU imajında torch gerekmesin); test_onarim.py ikisinin aynı
# pencereleri ürettiğini denetler.
def jsonl_oku(p: Path, alan: str, n: int | None) -> list[dict]:
    out = []
    with p.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                if alan != "text":
                    d["text"] = d[alan]
                out.append(d)
                if n and len(out) >= n:
                    break
    return out


def eval_pencereleri(docs_ids: list[list[int]], sep: int, pencere: int, adim: int):
    akis, belge = [], []
    for j, ids in enumerate(docs_ids):
        akis.append(sep); belge.append(-1)
        akis.extend(ids); belge.extend([j] * len(ids))
    akis = np.asarray(akis, dtype=np.int64)
    belge = np.asarray(belge, dtype=np.int64)
    N = len(akis)
    pen, s = [], 0
    while True:
        e = min(s + pencere, N - 1)
        pen.append((s, e, 0 if s == 0 else pencere - adim))
        if e >= N - 1:
            break
        s += adim
    return akis, belge, pen


def olustur(tok, docs: list[dict], satir: int, toplu: int, pencere: int = 1024, adim: int = 512) -> dict:
    assert pencere <= satir
    sep = tok.convert_tokens_to_ids("<|endoftext|>")
    metin = [d["text"] for d in docs]
    ids = [tok(t, add_special_tokens=False)["input_ids"] for t in metin]
    bayt = int(sum(len(t.encode("utf-8")) for t in metin))
    akis, belge, pen = eval_pencereleri(ids, sep, pencere, adim)
    R = -(-len(pen) // toplu) * toplu
    z = lambda: np.zeros((R, satir), dtype=np.int32)
    x, y, xs, ys, xp = z(), z(), z(), z(), z()
    sayilan = 0
    for r, (s, e, sb) in enumerate(pen):
        n = e - s
        x[r, :n] = akis[s:e]
        y[r, :n] = akis[s + 1:e + 1]
        xs[r, :n] = 1
        xp[r, :n] = np.arange(n)
        m = np.zeros(n, dtype=bool)
        m[sb:] = belge[s + 1 + sb:e + 1] >= 0
        ys[r, :n] = m
        sayilan += int(m.sum())
    assert sayilan == sum(map(len, ids)), (sayilan, sum(map(len, ids)))  # her belge tokenı tam bir kez sayılır
    return {"inputs": x, "targets": y, "inputs_segmentation": xs, "targets_segmentation": ys,
            "inputs_position": xp, "targets_position": xp.copy(), "bayt": np.int64(bayt),
            "meta": np.array(json.dumps({"belge": len(docs), "token": sayilan, "bayt": bayt, "pencere": len(pen),
                                         "satir": satir, "toplu": toplu, "pencere_boyu": pencere, "adim": adim}))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", required=True, help="HF tokenizer (depo adı ya da dizin)")
    ap.add_argument("--eval", required=True)
    ap.add_argument("--satir", type=int, default=2048)
    ap.add_argument("--toplu", type=int, required=True, help="küresel eval toplu boyu (cip x eval pdb)")
    ap.add_argument("--pencere", type=int, default=1024)
    ap.add_argument("--adim", type=int, default=512)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tok)
    d = olustur(tok, jsonl_oku(Path(a.eval), "text", None), a.satir, a.toplu, a.pencere, a.adim)
    np.savez_compressed(a.out, **d)
    print(json.loads(str(d["meta"])), flush=True)


if __name__ == "__main__":
    main()
