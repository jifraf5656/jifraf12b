#!/usr/bin/env python3
"""GGUF (llama.cpp) ile Türkçe bpb: reap_qwen3.py / eq0.kayan_olc ile aynı ölçü, belge başına eşli karşılaştırma.

Ölçü: her belge [<|endoftext|>] + belge tokenları olarak akışa eklenir, ayraç tahmini sayılmaz; kayan pencere
(varsayılan 1024, adım 512; ilk pencere hariç yalnız ikinci yarı sayılır); bpb = nll toplamı / ln2 / UTF-8 bayt.
Tokenlar HF tokenizer'ıyla (reap_qwen3.py gibi add_special_tokens=False) üretilir; logitler llama.cpp'den
(llama_cpp/jif_nll.cpp) gelir. --esli belge_nll_K.npz (reap_qwen3.py çıktısı) verilirse aynı belgeler üzerinde
fark ve belge örneklemeli (bootstrap) %95 aralık yazılır.

  python scripts/q3moe_bpb.py --gguf q3.gguf --jif-nll llama.cpp/build/bin/jif_nll --tokenizer budanmis_48 \\
      --eval tr.jsonl --esli reap/belge_nll_48.npz --out bpb.json
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

LN2 = math.log(2)


def jsonl_oku(p: Path, alan: str, n: int | None) -> list[dict]:
    """reap_qwen3.jsonl_oku ile birebir aynı (belge sırası ve sayısı eşli karşılaştırma için önemli)."""
    out = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                if alan != "text":
                    d["text"] = d[alan]
                out.append(d)
                if n and len(out) >= n:
                    break
    return out


def eval_pencereleri(docs_ids, sep: int, pencere: int, adim: int):
    """reap_qwen3.eval_pencereleri (eq0.kayan_olc) ile birebir aynı."""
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


def tokenizer_yukle(dizin: Path):
    try:
        from transformers import AutoTokenizer
        t = AutoTokenizer.from_pretrained(str(dizin))
        return (lambda s: t(s, add_special_tokens=False)["input_ids"]), t.convert_tokens_to_ids("<|endoftext|>")
    except Exception as e:                                    # transformers yoksa tokenizers (aynı hızlı tokenizer)
        print(f"[bpb] transformers kullanılamadı ({type(e).__name__}), tokenizers ile", file=sys.stderr)
        from tokenizers import Tokenizer
        t = Tokenizer.from_file(str(dizin / "tokenizer.json"))
        return (lambda s: t.encode(s, add_special_tokens=False).ids), t.token_to_id("<|endoftext|>")


def olc(a) -> dict:
    t0 = time.time()
    docs = jsonl_oku(Path(a.eval), a.eval_alan, a.belge)
    kodla, sep = tokenizer_yukle(Path(a.tokenizer))
    ids = [kodla(d["text"]) for d in docs]
    bayt = np.array([len(d["text"].encode("utf-8")) for d in docs], dtype=np.int64)
    akis, belge, pen = eval_pencereleri(ids, sep, a.pencere, a.adim)
    T = a.pencere + 1
    x = np.zeros((len(pen), T), dtype=np.int32)
    sb = np.zeros(len(pen), dtype=np.int32)
    gec = np.zeros((len(pen), T - 1), dtype=bool)
    bel = np.full((len(pen), T - 1), -1, dtype=np.int64)
    for r, (s, e, b0) in enumerate(pen):
        x[r, :e - s + 1] = akis[s:e + 1]
        sb[r] = b0
        pos = np.arange(b0, e - s)                            # girdi konumu; hedef akis[s + pos + 1]
        bel[r, pos] = belge[s + pos + 1]
        gec[r, pos] = bel[r, pos] >= 0
    bilgi = {"dosya": str(a.eval), "belge": len(docs), "bayt": int(bayt.sum()), "token": int(sum(map(len, ids))),
             "pencere": len(pen), "pencere_boyu": a.pencere, "adim": a.adim, "sayilan_hedef": int(gec.sum())}
    print("[bpb]", bilgi, file=sys.stderr, flush=True)
    with tempfile.TemporaryDirectory() as td:
        gi, ci = Path(td) / "g.bin", Path(td) / "c.bin"
        with open(gi, "wb") as f:
            np.array([len(pen), T], np.int32).tofile(f)
            sb.tofile(f)
            x.tofile(f)
        t1 = time.time()
        subprocess.run([a.jif_nll, a.gguf, str(gi), str(ci), str(a.threads), "1" if a.kv_f16 else "0"], check=True)
        sure = time.time() - t1
        lp = np.fromfile(ci, dtype=np.float32).reshape(len(pen), T - 1)
    if not np.isfinite(lp[gec]).all():
        sys.exit("sayılan konumlarda sonlu olmayan log-olasılık")
    nll = np.zeros(len(docs))
    np.add.at(nll, bel[gec], -lp[gec].astype(np.float64))
    bpb = float(nll.sum() / LN2 / bayt.sum())
    s = {"gguf": str(a.gguf), "bpb": round(bpb, 5), "degerlendirme": bilgi, "kv": "f16" if a.kv_f16 else "f32",
         "threads": a.threads, "llama_sure_sn": round(sure, 1),
         "islenen_token_sn": round(float(len(pen) * (T - 1) / sure), 1)}
    if all("kaynak" in d for d in docs):
        s["kaynak"] = {k: round(float(nll[[d["kaynak"] == k for d in docs]].sum() / LN2 /
                                      bayt[[d["kaynak"] == k for d in docs]].sum()), 4)
                       for k in sorted({d["kaynak"] for d in docs})}
    if a.esli:
        z = np.load(a.esli)
        ref_nll, ref_bayt = z["nll"], z["bayt"]
        if len(ref_nll) < len(docs) or not np.array_equal(ref_bayt[:len(docs)], bayt):
            s["esli"] = {"hata": "belge sayısı ya da baytları tutmuyor; eşli karşılaştırma yapılmadı",
                         "ref_belge": int(len(ref_nll)), "belge": len(docs)}
        else:
            ref = ref_nll[:len(docs)]
            fark = nll - ref
            rng = np.random.default_rng(0)
            bs = []
            for _ in range(2000):
                i = rng.integers(0, len(docs), len(docs))
                bs.append(fark[i].sum() / LN2 / bayt[i].sum())
            rb = float(ref.sum() / LN2 / bayt.sum())
            s["esli"] = {"dosya": str(a.esli), "ref_bpb": round(rb, 5), "fark": round(bpb - rb, 5),
                         "fark_yuzde": round(100 * (bpb - rb) / rb, 2),
                         "fark_95": [round(float(np.percentile(bs, 2.5)), 5), round(float(np.percentile(bs, 97.5)), 5)],
                         "belge_max_abs_fark_nat": round(float(np.abs(fark).max()), 4)}
    if a.belge_nll:
        np.savez(a.belge_nll, nll=nll, bayt=bayt)
    s["toplam_sure_dk"] = round((time.time() - t0) / 60, 2)
    return s


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--gguf", required=True)
    p.add_argument("--jif-nll", required=True, help="llama_cpp/jif_nll.cpp'den derlenen ikili")
    p.add_argument("--tokenizer", required=True, help="tokenizer.json içeren HF dizini")
    p.add_argument("--eval", required=True)
    p.add_argument("--eval-alan", default="text")
    p.add_argument("--belge", type=int, default=None, help="ilk N belge")
    p.add_argument("--pencere", type=int, default=1024)
    p.add_argument("--adim", type=int, default=512)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--kv-f16", type=int, default=1, help="1: KV f16 (llama.cpp varsayılanı), 0: f32")
    p.add_argument("--esli", help="reap_qwen3.py belge_nll_K.npz (aynı belgeler, aynı sıra)")
    p.add_argument("--belge-nll", help="belge başına nll'yi .npz olarak yaz")
    p.add_argument("--out")
    a = p.parse_args(argv)
    s = olc(a)
    print(json.dumps(s, indent=1, ensure_ascii=False))
    if a.out:
        Path(a.out).write_text(json.dumps(s, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
