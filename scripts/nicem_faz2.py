"""Faz 2 MoE kaydı nicemleme ölçümü (Kaggle CPU): fp / W3A8_H RTN / W3A8_H GPTQ (uzman başına, rota|paylas).
faz2_torch.faz2_yukle (softmax yönlendirici) + nicem_moe (banka GPTQ). Ölçü nicem2b ile aynı: TR val ilk N belge,
eq0.kayan_olc, belge düzeyi eşli bootstrap (fp'ye ve RTN'ye göre). Kalibrasyon: ilk N'den SONRAKİ val belgeleri.
Kullanım: python nicem_faz2.py KAYIT --qwen Q --tok TOK --veri VAL_ONEK --out DIR [--n 250] [--konf fp,W3A8_H,W3A8_H_GPTQ_PAYLAS]
          [--kalib-n 128 --kalib-T 1024 --lam 1 --zorla-n 4096]"""
import argparse, gc, json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("kayit"); a.add_argument("--qwen", required=True); a.add_argument("--tok", required=True)
    a.add_argument("--veri", required=True); a.add_argument("--out", required=True)
    a.add_argument("--n", type=int, default=250); a.add_argument("--konf", default="fp,W3A8_H,W3A8_H_GPTQ_PAYLAS")
    a.add_argument("--kalib-n", type=int, default=128); a.add_argument("--kalib-T", type=int, default=1024)
    a.add_argument("--lam", type=float, default=1.0); a.add_argument("--zorla-n", type=int, default=4096)
    a = a.parse_args()
    torch.set_grad_enabled(False)
    torch.set_num_threads(os.cpu_count() or 4)
    os.makedirs(a.out, exist_ok=True)
    import eq0, nicem_moe as nm
    from nicem2b import KONF
    from faz2_torch import faz2_yukle
    from tpu_veri import oku_megatron
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=a.tok); sep = sp.bos_id()
    ham = [[int(t) for t in d if int(t) != sep] for d in oku_megatron(Path(a.veri))]
    ham = [d for d in ham if len(d) >= 64]
    metinler = [sp.decode(d) for d in ham[:a.n]]
    docs = [list(sp.encode(t)) for t in metinler]
    bayt = np.array([len(t.encode("utf-8")) for t in metinler], dtype=np.float64)
    akis = []
    for d in ham[a.n:]:
        akis += [sep] + d
        if len(akis) >= a.kalib_n * a.kalib_T:
            break
    kalib = torch.tensor(akis[:a.kalib_n * a.kalib_T]).reshape(-1, a.kalib_T)
    print(f"[nicem-f2] {len(docs)} belge, kalibrasyon {tuple(kalib.shape)}", flush=True)
    konf = KONF["W3A8_H"]
    yap = {"fp": lambda m: m,
           "W3A8_H": lambda m: nm.rtn_uygula_moe(m, konf),
           "W3A8_H_GPTQ_ROTA": lambda m: nm.gptq_uygula_moe(m, kalib, konf, "rota")[0],
           "W3A8_H_GPTQ_PAYLAS": lambda m: nm.gptq_uygula_moe(m, kalib, konf, "paylas", lam=a.lam, zorla_n=a.zorla_n)[0]}
    nll, sonuc = {}, {}
    rng = np.random.default_rng(0)
    for ad in a.konf.split(","):
        t0 = time.time()
        m, bias, adim = faz2_yukle(a.kayit, a.qwen)
        m = yap[ad](m)
        r = eq0.kayan_olc(m, docs, sep, torch.device("cpu"), torch.float32, bias)
        del m; gc.collect()
        nll[ad] = np.asarray(r["nll"], dtype=np.float64)
        o = {"bpb": round(float(nll[ad].sum() / math.log(2) / bayt.sum()), 4), "sn": round(time.time() - t0), "adim": adim}
        for ref in ("fp", "W3A8_H"):
            if ref in nll and ref != ad:
                d = (nll[ad] - nll[ref]) / math.log(2)
                bs = [d[i].sum() / bayt[i].sum() for i in (rng.integers(0, len(d), len(d)) for _ in range(2000))]
                o[f"d_{ref}"] = round(float(d.sum() / bayt.sum()), 4)
                o[f"d_{ref}_95"] = [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]
        sonuc[ad] = o
        print(f"[nicem-f2] {ad} {json.dumps(o)}", flush=True)
        json.dump(sonuc, open(os.path.join(a.out, "nicem_faz2.json"), "w"), indent=1)
    print("[nicem-f2] bitti", json.dumps(sonuc), flush=True)


if __name__ == "__main__":
    main()
