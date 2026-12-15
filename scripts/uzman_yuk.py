"""Faz 2 MoE kaydı: uzman YÜK istatistikleri + TR bpb (CPU, torch; TPU gerekmez, JAX_PLATFORMS=cpu).
64 mü 128 uzman mı kararı için: ölü/az kullanılan uzman, etkin uzman sayısı, 0. kopya (öncelik bias'lı) payı,
dilim kapsaması (seçilen 8 uzman 8 dilimin hepsini mi kapsıyor = yoğuna eşdeğer mi), router keskinliği.
Yönlendirme MaxText qwen3 ile aynı: logit = x@gate + bias; top-k logitlerde; softmax yalnız top-k üzerinde; norm_topk.
Kullanım: python uzman_yuk.py KAYIT --qwen QWEN_DIR --tok TOK --veri VAL_ONEK --out DIR [--n 250] [--stat-n 120] [--bpb]
  KAYIT: .../faz2/checkpoints (son adım) ya da .../N/items.  --bpb: nicem2b ile aynı ölçü (kayan_olc, aynı ilk N belge)
  => faz 1 fp 0,7777 ile doğrudan kıyaslanır."""
import argparse, json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class MoEFFN(nn.Module):
    """Tek katman: gate (d,E), bias (E,), uzmanlar fp32 (64x28 katman ~8,5 GB RAM)."""

    def __init__(self, gate, bias, w0, w1, wo, k, l, kayit):
        super().__init__()
        self.gate = torch.from_numpy(np.ascontiguousarray(gate))            # d,E
        self.bias = None if bias is None else torch.from_numpy(np.ascontiguousarray(bias))
        self.w0 = torch.from_numpy(np.ascontiguousarray(w0))     # E,d,f (fp32: bpb faz 1 fp ile birebir kıyaslanır)
        self.w1 = torch.from_numpy(np.ascontiguousarray(w1))
        self.wo = torch.from_numpy(np.ascontiguousarray(wo))     # E,f,d
        self.k, self.l, self.kayit = k, l, kayit
        self.topla = False

    def forward(self, x):
        sh = x.shape
        h = x.reshape(-1, sh[-1]).float()
        lg = h @ self.gate
        if self.bias is not None:
            lg = lg + self.bias
        tv, ti = lg.topk(self.k, -1)
        w = tv.softmax(-1)
        w = w / w.sum(-1, keepdim=True)
        y = torch.zeros_like(h)
        E = self.gate.shape[1]
        for e in range(E):
            r, c = (ti == e).nonzero(as_tuple=True)
            if r.numel() == 0:
                continue
            xe = h[r]
            o = (F.silu(xe @ self.w0[e].float()) * (xe @ self.w1[e].float())) @ self.wo[e].float()
            y.index_add_(0, r, o * w[r, c, None])
        if self.topla:
            self.kayit.ekle(self.l, ti, w, lg)
        return y.reshape(sh).to(x.dtype)


class Kayit:
    def __init__(self, L, E, nd):
        self.L, self.E, self.nd = L, E, nd
        self.sec = np.zeros((L, E)); self.top1 = np.zeros((L, E)); self.agirlik = np.zeros((L, E))
        self.kapsama = np.zeros(L); self.dilim_say = np.zeros(L); self.w1 = np.zeros(L); self.ntok = np.zeros(L)
        self.kopya0 = np.zeros(L); self.marj = np.zeros(L)

    def ekle(self, l, ti, w, lg):
        t = ti.numpy(); ww = w.numpy(); n = t.shape[0]
        np.add.at(self.sec[l], t.ravel(), 1)
        np.add.at(self.agirlik[l], t.ravel(), ww.ravel())
        np.add.at(self.top1[l], t[:, 0], 1)
        dl = t % self.nd
        nds = np.array([len(set(r)) for r in dl])
        self.kapsama[l] += (nds == self.nd).sum(); self.dilim_say[l] += nds.sum()
        self.w1[l] += ww[:, 0].sum(); self.kopya0[l] += (t < self.nd).sum()
        s = lg.topk(self.k1 + 1, -1).values.numpy() if hasattr(self, "k1") else None
        if s is not None:
            self.marj[l] += (s[:, -2] - s[:, -1]).sum()  # k. ve k+1. logit farkı: sınırdaki kararlılık
        self.ntok[l] += n

    def ozet(self, gate_bias):
        L, E = self.L, self.E
        kat, olu, az = [], [], []
        for l in range(L):
            n = max(self.ntok[l], 1)
            pay = self.sec[l] / self.sec[l].sum()           # seçim payı, tekdüze = 1/E
            H = -(pay[pay > 0] * np.log(pay[pay > 0])).sum()
            r = {"katman": l, "etkin_uzman": round(float(np.exp(H)), 1), "cv": round(float(pay.std() / pay.mean()), 3),
                 "max_x": round(float(pay.max() * E), 2), "min_x": round(float(pay.min() * E), 3),
                 "olu": int((pay < 0.1 / E).sum()), "az": int((pay < 0.25 / E).sum()),
                 "kopya0_payi": round(float(self.kopya0[l] / (n * self.k1)), 3),
                 "tum_dilim_kapsama": round(float(self.kapsama[l] / n), 3), "ort_dilim": round(float(self.dilim_say[l] / n), 2),
                 "top1_agirlik": round(float(self.w1[l] / n), 3), "k_marj": round(float(self.marj[l] / n), 3)}
            if gate_bias is not None:
                b = gate_bias[:, l]
                r["bias_kopya0_ort"] = round(float(b[:self.nd].mean()), 3); r["bias_diger_ort"] = round(float(b[self.nd:].mean()), 3)
            kat.append(r)
            olu += [{"katman": l, "uzman": int(e), "pay_x": round(float(pay[e] * E), 3)} for e in np.where(pay < 0.1 / E)[0]]
        ort = {k: round(float(np.mean([r[k] for r in kat])), 3) for k in kat[0] if k != "katman"}
        return {"katmanlar": kat, "ortalama": ort, "olu_uzmanlar": olu,
                "secim_payi": (self.sec / self.sec.sum(1, keepdims=True)).round(5).tolist()}


def model_kur(kayit, qwen, kopya_k):
    from mt2jif import bul_items, params_oku, mt_to_sd
    from jifraf12b.model import JifrafLM
    import eq0
    items, adim = bul_items(kayit)
    print(f"[yuk] {items} (adım {adim})", flush=True)
    p = params_oku(items)
    p = p.get("params", p)
    dec = p["decoder"]
    ly = dict(dec["layers"])
    mb = ly.pop("moe_block")
    g = lambda x: np.asarray(x["kernel"] if isinstance(x, dict) else x, np.float32)
    gate = g(mb["gate"]); gb = mb["gate"].get("bias") if isinstance(mb["gate"], dict) else None
    gb = None if gb is None else np.asarray(gb, np.float32)
    W0, W1, WO = g(mb["wi_0"]), g(mb["wi_1"]), g(mb["wo"])                # E,L,d,f / E,L,f,d
    E, L, d, f = W0.shape
    print(f"[yuk] E={E} L={L} d={d} f={f} gate {gate.shape} bias {None if gb is None else gb.shape}", flush=True)
    if gb is not None and gb.shape[0] != E:
        gb = gb.T
    hc = json.loads((Path(qwen) / "config.json").read_text())
    F_ = int(hc["intermediate_size"])
    sahte = {"wi_0": {"kernel": np.zeros((d, L, F_), np.float32)}, "wi_1": {"kernel": np.zeros((d, L, F_), np.float32)},
             "wo": {"kernel": np.zeros((F_, L, d), np.float32)}}
    ly["mlp"] = sahte
    p2 = dict(p); p2["decoder"] = dict(dec); p2["decoder"]["layers"] = ly
    sd, bias = mt_to_sd(p2)
    del p2, sahte
    V = sd["embed.weight"].shape[0]
    m = JifrafLM(eq0.qwen_cfg(hc, vocab=V, tie=False))
    eksik, fazla = m.load_state_dict({k: torch.from_numpy(v) for k, v in sd.items()}, strict=False)
    assert not fazla and all(x.startswith("exit_norm") for x in eksik), (eksik, fazla)
    del sd
    nd = E // kopya_k
    kay = Kayit(L, E, nd); kay.k1 = nd  # top-k = dilim sayısı (64x384 top-8)
    for l, b in enumerate(m.blocks):
        b.ffn = MoEFFN(gate[:, l], None if gb is None else gb[:, l], W0[:, l], W1[:, l], WO[:, l], nd, l, kay)
    del W0, W1, WO
    bias_t = torch.zeros(V) if bias is None else torch.from_numpy(np.asarray(bias, np.float32))
    return m.eval(), bias_t, kay, gb, adim


def main():
    a = argparse.ArgumentParser()
    a.add_argument("kayit"); a.add_argument("--qwen", required=True); a.add_argument("--tok", required=True)
    a.add_argument("--veri", required=True); a.add_argument("--out", required=True)
    a.add_argument("--n", type=int, default=250); a.add_argument("--stat-n", type=int, default=120)
    a.add_argument("--kopya", type=int, default=8); a.add_argument("--bpb", action="store_true")
    a = a.parse_args()
    torch.set_grad_enabled(False)
    os.makedirs(a.out, exist_ok=True)
    m, bias, kay, gb, adim = model_kur(a.kayit, a.qwen, a.kopya)
    import sentencepiece as spm
    from tpu_veri import oku_megatron
    sp = spm.SentencePieceProcessor(model_file=a.tok); sep = sp.bos_id()
    ham = [[int(t) for t in d if int(t) != sep] for d in oku_megatron(Path(a.veri))]
    ham = [d for d in ham if len(d) >= 64][:a.n]
    metinler = [sp.decode(d) for d in ham]
    docs = [list(sp.encode(t)) for t in metinler]                       # nicem2b ile aynı yeniden kodlama
    bayt = np.array([len(t.encode("utf-8")) for t in metinler], dtype=np.float64)
    # 1) yük istatistiği: ilk stat-n belge, örtüşmesiz 1024'lük pencereler
    t0 = time.time()
    akis = []
    for d in docs[:a.stat_n]:
        akis += [sep] + d
    for b in m.blocks:
        b.ffn.topla = True
    for s in range(0, len(akis) - 1, 1024):
        m(torch.tensor([akis[s:s + 1024]]))
    for b in m.blocks:
        b.ffn.topla = False
    oz = kay.ozet(gb); oz["adim"] = adim; oz["stat_token"] = int(kay.ntok[0])
    json.dump(oz, open(os.path.join(a.out, "uzman_yuk.json"), "w"), indent=1, ensure_ascii=False)
    for r in oz["katmanlar"]:
        print("[yuk] " + json.dumps(r, ensure_ascii=False), flush=True)
    print(f"[yuk] ORTALAMA {json.dumps(oz['ortalama'], ensure_ascii=False)} | ölü toplam {len(oz['olu_uzmanlar'])} "
          f"| {oz['stat_token']} token, {time.time() - t0:.0f} sn", flush=True)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        P = np.array(oz["secim_payi"]) * kay.E
        fig, ax = plt.subplots(figsize=(12, 5))
        im = ax.imshow(P, aspect="auto", cmap="viridis", vmin=0, vmax=min(4, P.max()))
        ax.set_xlabel("uzman (e%8 = dilim, e//8 = kopya)"); ax.set_ylabel("katman"); fig.colorbar(im, label="seçim payı × E (1 = tekdüze)")
        fig.tight_layout(); fig.savefig(os.path.join(a.out, "uzman_yuk.png"), dpi=110)
    except Exception as e:
        print("[yuk] PNG yok:", e)
    # 2) TR bpb (nicem2b ile aynı ölçü ve belgeler)
    if a.bpb:
        import eq0
        t0 = time.time()
        r = eq0.kayan_olc(m, docs, sep, torch.device("cpu"), torch.float32, bias)
        nll = np.asarray(r["nll"], dtype=np.float64)
        bpb = nll.sum() / math.log(2) / bayt.sum()
        np.save(os.path.join(a.out, "nll_belge.npy"), nll)
        oz["bpb"] = round(float(bpb), 4)
        json.dump(oz, open(os.path.join(a.out, "uzman_yuk.json"), "w"), indent=1, ensure_ascii=False)
        print(f"[yuk] bpb {bpb:.4f} ({len(docs)} belge, {time.time() - t0:.0f} sn; faz 1 yoğun fp 0,7777)", flush=True)


if __name__ == "__main__":
    main()
