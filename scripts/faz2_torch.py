"""Faz 2 MaxText Qwen3-MoE kaydı -> PyTorch JifrafLM (banka düzenli uzmanlar), nicem_moe.py ile uyumlu.
Yönlendirme MaxText qwen3 ile aynı: logit = x@gate + routed bias; top-k logitlerde; softmax yalnız top-k üzerinde;
norm_topk_prob (softmax sonrası etkisiz). Ortak uzman yok. nicem_moe.yonlendir, modülün kendi `yonlendir`'ini çağırır.
Kullanım (kütüphane):  m, bias, adim = faz2_yukle(KAYIT, QWEN_DIR)   # KAYIT: .../faz2/checkpoints ya da .../N/items
Bellek: 64 uzman x 28 katman fp32 ~8,5 GB (okuma sırasında geçici olarak ~2 katı)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class Qwen3MoE(nn.Module):
    """FineGrainedMoE arayüzü (E, k, router, experts, expert_bias, n_visits, visit, last_topi, preroute) +
    qwen3 softmax yönlendirme. experts: bank.ExpertBank (ya da nicem_moe.QBank, aynı experts[e](x) arayüzü)."""

    def __init__(self, d: int, E: int, f: int, k: int):
        super().__init__()
        from jifraf12b.bank import ExpertBank
        self.E, self.k = E, k
        self.router = nn.Linear(d, E, bias=True)
        self.experts = ExpertBank(E, d, f)
        self.register_buffer("expert_bias", torch.zeros(E), persistent=False)   # nicem_moe uyumu (kullanılmaz)
        self.n_visits, self.visit, self.preroute = 1, 0, False
        self.last_topi = None
        self.loc_list: list = []

    def yonlendir(self, xf: torch.Tensor, k: int | None = None):
        sel = self.router(xf.float()) if self.router.weight.dtype == torch.float32 else self.router(xf).float()
        return torch.topk(sel, k or self.k, dim=-1).indices, sel

    def forward(self, x: torch.Tensor, prev=None):
        B, T, D = x.shape
        xf = x.reshape(-1, D)
        topi, sel = self.yonlendir(xf)
        g = sel.gather(-1, topi).softmax(-1)
        g = g / g.sum(-1, keepdim=True)
        self.last_topi = topi.detach()
        out = torch.zeros(xf.shape, dtype=torch.float32, device=x.device)
        for e in range(self.E):
            r, c = (topi == e).nonzero(as_tuple=True)
            if r.numel():
                out.index_add_(0, r, self.experts[e](xf[r]).float() * g[r, c, None])
        z = x.new_zeros((), dtype=torch.float32)
        return out.to(x.dtype).reshape(B, T, D), z, z


def faz2_yukle(kayit: str, qwen: str, kopya: int = 8):
    from mt2jif import bul_items, params_oku, mt_to_sd
    from jifraf12b.model import JifrafLM
    import eq0
    items, adim = bul_items(kayit)
    print(f"[faz2_torch] {items} (adım {adim})", flush=True)
    p = params_oku(items)
    p = p.get("params", p)
    dec = p["decoder"]
    ly = dict(dec["layers"])
    mb = ly.pop("moe_block")
    g = lambda x: np.asarray(x["kernel"] if isinstance(x, dict) else x, np.float32)
    gate = g(mb["gate"])                                                    # d,L,E
    gb = mb["gate"].get("bias") if isinstance(mb["gate"], dict) else None
    W0, W1, WO = g(mb["wi_0"]), g(mb["wi_1"]), g(mb["wo"])                # E,L,d,f / E,L,f,d
    E, L, d, f = W0.shape
    if gb is not None:
        gb = np.asarray(gb, np.float32)
        if gb.shape[0] != E:
            gb = gb.T                                                       # -> E,L
    hc = json.loads((Path(qwen) / "config.json").read_text())
    F_ = int(hc["intermediate_size"])
    ly["mlp"] = {k: {"kernel": np.zeros(s, np.float32)} for k, s in (("wi_0", (d, L, F_)), ("wi_1", (d, L, F_)), ("wo", (F_, L, d)))}
    p2 = dict(p); p2["decoder"] = dict(dec); p2["decoder"]["layers"] = ly
    sd, bias = mt_to_sd(p2)
    del p2, ly
    V = sd["embed.weight"].shape[0]
    m = JifrafLM(eq0.qwen_cfg(hc, vocab=V, tie=False))
    eksik, fazla = m.load_state_dict({k: torch.from_numpy(v) for k, v in sd.items()}, strict=False)
    assert not fazla and all(x.startswith("exit_norm") for x in eksik), (eksik, fazla)
    del sd
    k = E // kopya
    with torch.no_grad():
        for l, blk in enumerate(m.blocks):
            ffn = Qwen3MoE(d, E, f, k)
            ffn.router.weight.copy_(torch.from_numpy(np.ascontiguousarray(gate[:, l].T)))
            if gb is None:
                ffn.router.bias.zero_()
            else:
                ffn.router.bias.copy_(torch.from_numpy(np.ascontiguousarray(gb[:, l])))
            ffn.experts.w1.copy_(torch.from_numpy(W0[:, l]))
            ffn.experts.w3.copy_(torch.from_numpy(W1[:, l]))
            ffn.experts.w2.copy_(torch.from_numpy(WO[:, l]))
            blk.ffn, blk.is_moe = ffn, True
    del W0, W1, WO, p, mb
    print(f"[faz2_torch] E={E} top-{k} f={f} L={L} router bias {'var' if gb is not None else 'yok'}", flush=True)
    bias_t = torch.zeros(V) if bias is None else torch.from_numpy(np.asarray(bias, np.float32))
    return m.eval(), bias_t, adim
