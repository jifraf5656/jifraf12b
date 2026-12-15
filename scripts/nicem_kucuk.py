"""Küçük model CPU testi: W3A8 + Hadamard-128, RTN vs GPTQ vs GPTQ+QAT (nicem2b ile aynı biçim ve ölçü).

JIFRAF-2B ile aynı mimari sınıf (JifrafLM, qwen3_yogun: GQA, q/k-norm, SwiGLU, RMSNorm), küçük boyut, bayt düzeyi
sözlük (bpb = token başına nll / ln2). Türkçe metin JSONL dosyalarından okunur (alanlar: messages[].content (sistem
hariç), ifade_a, ifade_b, referans, text). Belgeler karıştırılır; eğitim / kalibrasyon+QAT (eğitimden) / değerlendirme
(ayrık) bölünür. Değerlendirme belgeleri ne eğitimde ne GPTQ kalibrasyonunda ne QAT'te görülür.

Kullanım: python nicem_kucuk.py --jsonl a.jsonl b.jsonl ... --out OUT [--egit-adim 1500] [--qat-adim 300]
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

B_ = Path(__file__).resolve().parent
sys.path.insert(0, str(B_)); sys.path.insert(0, str(B_.parent))

from jifraf12b import JifrafLM  # noqa: E402
import eq0  # noqa: E402
import nicem2b  # noqa: E402
import nicem_gptq as ng  # noqa: E402

SEP = 256


def metin_oku(yollar):
    out = []
    for p in yollar:
        for s in Path(p).read_text(encoding="utf-8").splitlines():
            if not s.strip():
                continue
            r = json.loads(s)
            if "messages" in r:
                t = "\n".join(m["content"] for m in r["messages"] if m.get("role") != "system")
            elif "text" in r:
                t = r["text"]
            else:
                t = "\n".join(str(r.get(k, "")) for k in ("ifade_a", "ifade_b", "referans") if r.get(k))
            if len(t.encode("utf-8")) >= 64:
                out.append(t)
    return sorted(set(out))


def kod(t):
    return list(t.encode("utf-8"))


def akis(docs):
    a = []
    for d in docs:
        a.append(SEP); a.extend(d)
    return torch.tensor(a, dtype=torch.long)


def parcala(a, T, n=None, g=None):
    if n is None:
        k = (len(a) - 1) // T
        return a[:k * T].view(k, T)
    i = torch.randint(0, len(a) - T - 1, (n,), generator=g)
    return torch.stack([a[j:j + T] for j in i])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jsonl", nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--d", type=int, default=256); p.add_argument("--L", type=int, default=6)
    p.add_argument("--ffn", type=int, default=768)
    p.add_argument("--T", type=int, default=256); p.add_argument("--B", type=int, default=24)
    p.add_argument("--egit-adim", type=int, default=1500); p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--deger-oran", type=float, default=0.15)
    p.add_argument("--kalib-n", type=int, default=128)
    p.add_argument("--qat-adim", type=int, default=300)
    p.add_argument("--qat-param", default="hepsi", choices=("hepsi", "olcek"))
    p.add_argument("--qat-lr-w", type=float, default=2e-5); p.add_argument("--qat-lr-s", type=float, default=1e-4)
    p.add_argument("--konf", default="fp,W3A8,W3A8_H,W3A8_H_GPTQ,W3A8_H_GPTQ_QAT")
    p.add_argument("--tohum", type=int, default=0)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.tohum); random.seed(a.tohum)

    metinler = metin_oku(a.jsonl)
    random.Random(a.tohum).shuffle(metinler)
    nd = max(20, int(len(metinler) * a.deger_oran))
    deger, egit = metinler[:nd], metinler[nd:]
    ni = max(10, nd // 2)
    izle, egit = egit[:ni], egit[ni:]          # erken durdurma için ayrı izleme kümesi (değerlendirmeden ayrık)
    docs_d = [kod(t) for t in deger]
    bayt = np.array([len(d) for d in docs_d], dtype=np.float64)
    a_e = akis([kod(t) for t in egit])
    x_i = parcala(akis([kod(t) for t in izle]), a.T + 1)
    print(f"[kucuk] {len(egit)} eğitim belgesi ({len(a_e)} bayt), {len(deger)} değerlendirme belgesi ({bayt.sum():.0f} bayt)",
          flush=True)

    hc = {"num_hidden_layers": a.L, "hidden_size": a.d, "num_attention_heads": a.d // 64, "num_key_value_heads": max(1, a.d // 128),
          "head_dim": 64, "intermediate_size": a.ffn, "rope_theta": 10000.0, "tie_word_embeddings": False, "vocab_size": SEP + 1}
    cfg = eq0.qwen_cfg(hc, vocab=SEP + 1, tie=False)
    pt = a.out / "kucuk_model.pt"
    g = torch.Generator().manual_seed(a.tohum)
    if pt.exists():
        m = JifrafLM(cfg); m.load_state_dict(torch.load(pt)); m.eval()
        print("[kucuk] kayıtlı model yüklendi", flush=True)
    else:
        m = JifrafLM(cfg)
        print(f"[kucuk] model: {sum(p.numel() for p in m.parameters()) / 1e6:.2f} M parametre", flush=True)
        opt = torch.optim.AdamW(m.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
        t0 = time.time()
        isin = 100
        en_iyi, en_sd = float("inf"), None
        for s in range(a.egit_adim):
            k = (s + 1) / isin if s < isin else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - isin) / (a.egit_adim - isin)))
            for pg in opt.param_groups:
                pg["lr"] = a.lr * k
            x = parcala(a_e, a.T + 1, a.B, g)
            lg = m.final_logits(m.hidden(x[:, :-1]))
            loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1))
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            if (s + 1) % 100 == 0:
                m.eval()
                with torch.no_grad():
                    li = F.cross_entropy(m.final_logits(m.hidden(x_i[:, :-1])).reshape(-1, SEP + 1), x_i[:, 1:].reshape(-1)).item()
                m.train()
                if li < en_iyi:
                    en_iyi, en_sd = li, copy.deepcopy(m.state_dict())
                print(f"[egit] adım {s + 1} eğitim {loss.item() / math.log(2):.3f} izleme {li / math.log(2):.3f} bpb "
                      f"{time.time() - t0:.0f} sn", flush=True)
        if en_sd is not None:
            m.load_state_dict(en_sd)
            print(f"[egit] en iyi izleme {en_iyi / math.log(2):.3f} bpb", flush=True)
        m.eval()
        torch.save(m.state_dict(), pt)

    def taze():
        mm = JifrafLM(cfg); mm.load_state_dict(m.state_dict()); return mm.eval()

    ol = nicem2b.outlier(m, docs_d, n=20)
    (a.out / "outlier.json").write_text(json.dumps(ol, indent=1))
    print("[outlier] en sivri 4:", json.dumps(dict(list(ol.items())[:4])), flush=True)

    gk = torch.Generator().manual_seed(a.tohum + 1)
    kalib = parcala(a_e, a.T, a.kalib_n, gk)
    qat_veri = parcala(a_e, a.T)
    sonuc, ref, rtn = {}, None, None
    olc = dict(pencere=a.T, adim=a.T // 2, B=8)
    for ad in a.konf.split(","):
        t = time.time()
        temel = ad.replace("_GPTQ", "").replace("_QAT", "").replace("_RTNQAT", "")
        konf = nicem2b.KONF.get(temel)
        if ad == "fp":
            mm = m
        elif ad.endswith("_GPTQ") or ad.endswith("_GPTQ_QAT"):
            mm = ng.gptq_uygula(taze(), kalib, konf)
            if ad.endswith("_QAT"):
                mm = ng.qat_uygula(mm, m, qat_veri, adim=a.qat_adim, B=8, lr_w=a.qat_lr_w, lr_s=a.qat_lr_s,
                                   param=a.qat_param)
        elif ad.endswith("_RTNQAT"):
            mm = ng.qat_uygula(ng.rtn_uygula(taze(), konf), m, qat_veri, adim=a.qat_adim, B=8, lr_w=a.qat_lr_w,
                               lr_s=a.qat_lr_s, param=a.qat_param)
        else:
            mm = nicem2b.uygula(taze(), konf)
        with torch.no_grad():
            r, nll = ng.bpb_olc(mm, docs_d, SEP, bayt, ref_nll=ref, rtn_nll=rtn if ad != temel else None, **olc)
        if ref is None:
            ref = nll
        if ad == "W3A8_H":
            rtn = nll
        r["sn"] = round(time.time() - t)
        sonuc[ad] = r
        print(f"[nicem] {ad} {json.dumps(r)}", flush=True)
        (a.out / "nicem_ozet.json").write_text(json.dumps(sonuc, indent=1))
    print("[nicem] bitti", json.dumps(sonuc), flush=True)


if __name__ == "__main__":
    main()
