"""JIFRAF-2B nicemleme kararı (Kaggle CPU, kotasız): gerçek kayıtta aktivasyon outlier taraması + fake-quant TR bpb.
Soru: 2 bit mi, 3 bit + Hadamard A8 mi? (gemini/hadamard_quant.py sentetik bulgusunun gerçek ölçümü; 3. göz 8 Ara önerileriyle)
- Ağırlık: grup başı ASİMETRİK (sıfır noktalı), MSE kırpma ızgarası 0,70-1,00; grup 128 (2 bitte 64). Gömme/lm_head fp.
- Aktivasyon: token başı simetrik int8 absmax.
- Hadamard: x@H ve W@H girdi ekseninde, blok 128 (H) ya da geniş blok 1024 (Hg; down_proj 3072 = 3×1024).
- Ölçü: TR bpb, belge düzeyinde eşli bootstrap %95 aralık (fp'ye göre Δ).
- GPTQ / kısa QAT (nicem_gptq.py): konf adına sonek: _GPTQ (GPTQ), _GPTQ_QAT (GPTQ + KD-QAT, ağırlık+ölçek),
  _GPTQ_QATS (GPTQ + KD-QAT, yalnız ölçek; CPU belleği dostu). Ör. W3A8_H_GPTQ. Kalibrasyon ve QAT verisi değerlendirme
  belgelerinden SONRAKİ belgelerden alınır (ayrık). Sonekli satırlarda d_rtn = aynı biçimin RTN'sine göre eşli Δ.
Kullanım: python nicem2b.py --pt MODEL.pt --qwen QDIR --tok tok_64k.model --tr tr.jsonl --out OUT [--n 200] [--konf a,b,...]
  GPTQ: --konf fp,W3A8_H,W3A8_H_GPTQ,W3A8_H_GPTQ_QATS [--kalib-n 128 --kalib-T 1024 --qat-adim 200]"""
from __future__ import annotations
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

B = Path(__file__).resolve().parent
sys.path.insert(0, str(B)); sys.path.insert(0, str(B.parent))

ATT, MLP = ("wq", "wk", "wv", "wo"), ("w1", "w2", "w3")


def fwht(x: torch.Tensor, blok: int) -> torch.Tensor:
    """Son eksende blok-köşegen ortonormal Walsh-Hadamard (blok 2'nin kuvveti)."""
    sh = x.shape
    n = sh[-1]
    assert n % blok == 0 and blok & (blok - 1) == 0, (n, blok)
    y = x.reshape(-1, n // blok, blok).clone()
    h = 1
    while h < blok:
        y = y.view(-1, n // blok, blok // (2 * h), 2, h)
        a, b = y[..., 0, :], y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2)
        h *= 2
    return (y.reshape(sh) / math.sqrt(blok))


def w_nicem(w: torch.Tensor, bit: int, grup: int) -> torch.Tensor:
    """Grup başı asimetrik nicemleme, MSE kırpma ızgarası."""
    o, i = w.shape
    g = w.reshape(o, i // grup, grup)
    q = 2 ** bit - 1
    best, best_e = None, None
    mn0, mx0 = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    for c in (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7):
        mn, mx = mn0 * c, mx0 * c
        s = ((mx - mn) / q).clamp_min(1e-8)
        z = torch.round(-mn / s)
        r = (torch.clamp(torch.round(g / s) + z, 0, q) - z) * s
        e = ((r - g) ** 2).sum(-1, keepdim=True)
        if best is None:
            best, best_e = r, e
        else:
            m = e < best_e
            best = torch.where(m, r, best); best_e = torch.where(m, e, best_e)
    return best.reshape(o, i)


def a_nicem(x: torch.Tensor, bit: int) -> torch.Tensor:
    q = 2 ** (bit - 1) - 1
    s = (x.abs().amax(-1, keepdim=True) / q).clamp_min(1e-8)
    return torch.clamp(torch.round(x / s), -q, q) * s


class QLin(nn.Module):
    def __init__(self, lin: nn.Linear, wbit, abit, blok):
        super().__init__()
        w = lin.weight.data.float()
        self.blok, self.abit = blok, abit
        if blok:
            b = min(blok, w.shape[1]) if w.shape[1] % blok == 0 else 128
            self.blok = b
            w = fwht(w, b)
        if wbit < 16:
            w = w_nicem(w, wbit, 64 if wbit <= 2 else 128)
        self.register_buffer("w", w)

    def forward(self, x):
        if self.blok:
            x = fwht(x.float(), self.blok)
        if self.abit:
            x = a_nicem(x, self.abit)
        return F.linear(x, self.w)


KONF = {  # ad: (att_wbit, mlp_wbit, abit, blok)
    "fp": None,
    "W16A8": (16, 16, 8, 0), "W16A8_H": (16, 16, 8, 128),
    "W4A8_H": (4, 4, 8, 128),
    "W3A16": (3, 3, 0, 0), "W3A16_H": (3, 3, 0, 128),
    "W3A8": (3, 3, 8, 0), "W3A8_H": (3, 3, 8, 128), "W3A8_Hg": (3, 3, 8, 1024),
    "W2A16_H": (2, 2, 0, 128), "W2A8": (2, 2, 8, 0), "W2A8_H": (2, 2, 8, 128),
    "K8_3A8_H": (8, 3, 8, 128),  # karma: attention 8 bit, MLP 3 bit
}


SONEK = (("_GPTQ_QATS", "gptq_qats"), ("_GPTQ_QAT", "gptq_qat"), ("_GPTQ", "gptq"))


def konf_coz(ad):
    """'W3A8_H_GPTQ_QAT' -> ('W3A8_H', 'gptq_qat'); soneksiz ad -> (ad, 'rtn')."""
    for sn, y in SONEK:
        if ad.endswith(sn):
            return ad[: -len(sn)], y
    return ad, "rtn"


def kalib_tensor(docs, sep, n, T):
    """Belgeleri ayırıcıyla birleştirip (n, T) parçalara böl (az veri varsa olan kadar)."""
    akis = []
    for d in docs:
        akis.append(sep); akis.extend(d)
    k = min(n, len(akis) // T)
    assert k > 0, "kalibrasyon için belge yetmedi"
    return torch.tensor(akis[: k * T], dtype=torch.long).view(k, T)


def gptq_hatti(m_fp, yukle, konf, yontem, kalib, a):
    import nicem_gptq as ng
    mm = ng.gptq_uygula(yukle(), kalib, konf, act_order=a.act_order, B=a.kalib_B)
    if yontem in ("gptq_qat", "gptq_qats"):
        mm = ng.qat_uygula(mm, m_fp, kalib, adim=a.qat_adim, B=a.qat_B, lr_w=a.qat_lr_w, lr_s=a.qat_lr_s,
                           param="hepsi" if yontem == "gptq_qat" else "olcek")
    return mm


def uygula(m, konf):
    for blk in m.blocks if hasattr(m, "blocks") else m.layers:
        for alt in blk.modules():
            for ad in ATT + MLP:
                lin = getattr(alt, ad, None)
                if isinstance(lin, nn.Linear):
                    wb = konf[0] if ad in ATT else konf[1]
                    setattr(alt, ad, QLin(lin, wb, konf[2], konf[3]))
    return m


def outlier(m, docs, n=20):
    st = {}
    def kanca(ad):
        def f(mod, inp, out):
            a = inp[0].detach().abs().reshape(-1, inp[0].shape[-1]).amax(0)
            st[ad] = torch.maximum(st[ad], a) if ad in st else a
        return f
    hs = [mod.register_forward_hook(kanca(ad)) for ad, mod in m.named_modules() if isinstance(mod, nn.Linear) and ad.split(".")[-1] in ATT + MLP]
    with torch.no_grad():
        for d in docs[:n]:
            m.hidden(torch.tensor([d[:1024]]))
    for h in hs:
        h.remove()
    r = {ad: {"max": float(a.max()), "max_medyan": float(a.max() / a.median().clamp_min(1e-6)), "top5": a.topk(5).indices.tolist()}
         for ad, a in st.items()}
    return dict(sorted(r.items(), key=lambda kv: -kv[1]["max_medyan"]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pt", type=Path, required=True); p.add_argument("--qwen", type=Path, required=True)
    p.add_argument("--tok", type=Path, required=True); p.add_argument("--tr", type=Path, default=None)
    p.add_argument("--veri", default=None, help="Megatron önek (ör. .../tr_web_val): görülmemiş val belgeleri, tok ile metne çözülür")
    p.add_argument("--out", type=Path, required=True); p.add_argument("--n", type=int, default=200)
    p.add_argument("--konf", default=",".join(KONF))
    p.add_argument("--kalib-n", type=int, default=128); p.add_argument("--kalib-T", type=int, default=1024)
    p.add_argument("--kalib-B", type=int, default=4); p.add_argument("--act-order", action="store_true")
    p.add_argument("--qat-adim", type=int, default=200); p.add_argument("--qat-B", type=int, default=4)
    p.add_argument("--qat-lr-w", type=float, default=2e-5); p.add_argument("--qat-lr-s", type=float, default=1e-4)
    a = p.parse_args()
    import eq0, eq1a
    gptq_var = any(konf_coz(k)[1] != "rtn" for k in a.konf.split(","))
    nk = 4 * a.kalib_n if gptq_var else 0       # kalibrasyon/QAT belgesi (değerlendirme belgelerinden sonra)
    a.out.mkdir(parents=True, exist_ok=True)
    ns = argparse.Namespace(qwen=a.qwen, gomme=a.pt, tok=a.tok)
    m, bias, kod = eq1a.tohum_yukle(ns)
    if a.veri:
        from tpu_veri import oku_megatron
        import sentencepiece as spm
        sp = spm.SentencePieceProcessor(model_file=str(a.tok))
        ham = [[int(t) for t in d if int(t) != kod.sep] for d in oku_megatron(Path(a.veri))]
        ham = [d for d in ham if len(d) >= 64][:a.n + nk]
        metinler = [sp.decode(d) for d in ham]
    else:
        metinler = [json.loads(s)["text"] for s in a.tr.read_text().splitlines()[:a.n + nk]]
    metinler, kalib_m = metinler[:a.n], metinler[a.n:]
    docs = [kod(t) for t in metinler]
    bayt = np.array([len(t.encode("utf-8")) for t in metinler], dtype=np.float64)
    print(f"[nicem] {len(docs)} belge, {sum(map(len, docs))} token, {bayt.sum():.0f} bayt", flush=True)
    kalib = kalib_tensor([kod(t) for t in kalib_m], kod.sep, a.kalib_n, a.kalib_T) if gptq_var else None
    if kalib is not None:
        print(f"[nicem] kalibrasyon/QAT: {len(kalib_m)} ayrık belge -> {tuple(kalib.shape)}", flush=True)
    ol = outlier(m, docs)
    (a.out / "outlier.json").write_text(json.dumps(ol, indent=1))
    print("[outlier] en sivri 8:", json.dumps(dict(list(ol.items())[:8])), flush=True)
    sonuc, ref, rtn_nll = {}, None, {}
    rng = np.random.default_rng(0)
    for ad in a.konf.split(","):
        t = time.time()
        temel, yontem = konf_coz(ad)
        if KONF[temel] is None:
            mm = m
        elif yontem == "rtn":
            mm = uygula(eq1a.tohum_yukle(ns)[0], KONF[temel])
        else:
            mm = gptq_hatti(m, lambda: eq1a.tohum_yukle(ns)[0], KONF[temel], yontem, kalib, a)
        r = eq0.kayan_olc(mm, docs, kod.sep, torch.device("cpu"), torch.float32, bias)
        nll = np.asarray(r["nll"], dtype=np.float64)
        bpb = nll.sum() / math.log(2) / bayt.sum()
        if ref is None:
            ref = nll
        d = (nll - ref) / math.log(2)
        bs = [d[i].sum() / bayt[i].sum() for i in (rng.integers(0, len(d), len(d)) for _ in range(2000))]
        sonuc[ad] = {"bpb": round(bpb, 4), "d_bpb": round(d.sum() / bayt.sum(), 4),
                     "aralik95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
                     "sn": round(time.time() - t)}
        if yontem == "rtn":
            rtn_nll[temel] = nll
        elif temel in rtn_nll:   # aynı biçimin RTN'sine göre eşli fark (aynı belgeler, aynı bootstrap)
            d2 = (nll - rtn_nll[temel]) / math.log(2)
            rng2 = np.random.default_rng(0)
            bs2 = [d2[i].sum() / bayt[i].sum() for i in (rng2.integers(0, len(d2), len(d2)) for _ in range(2000))]
            sonuc[ad]["d_rtn"] = round(d2.sum() / bayt.sum(), 4)
            sonuc[ad]["d_rtn_aralik95"] = [round(float(np.percentile(bs2, 2.5)), 4), round(float(np.percentile(bs2, 97.5)), 4)]
        print(f"[nicem] {ad} {json.dumps(sonuc[ad])}", flush=True)
        (a.out / "nicem_ozet.json").write_text(json.dumps(sonuc, indent=1))
        del mm
    print("[nicem] bitti", json.dumps(sonuc), flush=True)


if __name__ == "__main__":
    main()
