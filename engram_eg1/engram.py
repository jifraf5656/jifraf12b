"""Engram: n-gram koşullu bellek (DeepSeek 2601.07372; Qwen4 PLE ile aynı aile).

Her konum t için son-ek n-gram'ları (n=2: t-1,t; n=3: t-2,t-1,t) çok başlı hash ile ayrı asal boyutlu
tablolara adreslenir, satırlar birleştirilir (e). Adres yalnız token kimliklerine bağlıdır: çıkarımda
tablo RAM/SSD'de durup önceden getirilebilir (GPU belleğine girmez).

Kapılı mod (Engram):
    k = W_k e,  v = W_v e
    a = sigmoid(<RMSNorm(h), RMSNorm(k)> / sqrt(d))
    u = a * v
    y = u + SiLU(nedensel_derinlemesine_evrişim(RMSNorm(u)))      (çekirdek 4)
Kapısız mod (Over-Encoding kontrol kolu): y = W_v e.

Başlatma: tablo N(0, 0.02), W_v SIFIR (üçüncü göz: ikisi birden sıfırsa öğrenmez). Böylece eklenen
modül başlangıçta modele hiçbir şey katmaz; dondurulmuş modele sonradan takılabilir.
Artımlı çözme: önceki en çok 2 token kimliği (prev_ids) ve evrişim için önceki 3 u (prev_u) verilirse
sonuç tam dizi ileri geçişiyle birebir aynıdır (model.run bunları KVCache'te tutar).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ENGRAM_NS, JifrafConfig, engram_sizes


class _Norm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x) * self.weight


class Engram(nn.Module):
    def __init__(self, cfg: JifrafConfig, layer: int):
        super().__init__()
        self.layer = layer
        self.gated = cfg.engram_gated
        self.V = cfg.vocab_size
        sizes = engram_sizes(cfg)
        self.nh = len(sizes)
        self.dh = cfg.engram_dim // self.nh
        e = self.dh * self.nh
        d = cfg.d_model
        self.tables = nn.Embedding(sum(sizes), self.dh)
        off = torch.tensor([0] + sizes[:-1], dtype=torch.long).cumsum(0)
        self.register_buffer("offsets", off, persistent=False)
        self.register_buffer("sizes", torch.tensor(sizes, dtype=torch.long), persistent=False)
        g = torch.Generator().manual_seed(1009 + layer)
        # baş başına 3 tek sayılı çarpan (31 bit; int64 taşmaz: (V+1) * 2^31 < 2^63)
        mult = torch.randint(1, 2**30, (self.nh, 3), generator=g, dtype=torch.long) * 2 + 1
        self.register_buffer("mult", mult, persistent=False)
        hn = []
        for n in ENGRAM_NS:
            hn += [n] * cfg.engram_heads
        self.register_buffer("head_n", torch.tensor(hn, dtype=torch.long), persistent=False)
        self.wv = nn.Linear(e, d, bias=False)
        if self.gated:
            self.wk = nn.Linear(e, d, bias=False)
            self.nq, self.nk, self.nv = _Norm(d), _Norm(d), _Norm(d)
            self.conv = nn.Conv1d(d, d, 4, groups=d, bias=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.tables.weight, std=0.02)
        nn.init.zeros_(self.wv.weight)
        if self.gated:
            nn.init.normal_(self.wk.weight, std=0.02)
            nn.init.normal_(self.conv.weight, std=0.02)

    def addresses(self, ids: torch.Tensor, prev_ids: torch.Tensor | None = None) -> torch.Tensor:
        """ids (B,T) -> tablo satır indisleri (B,T,nh). prev_ids (B,p<=2): ids'ten hemen önceki tokenlar.
        Dizi başı dolgusu: kimlik V."""
        ids = ids.long()
        p = 0 if prev_ids is None else prev_ids.size(1)
        if p:
            ids = torch.cat([prev_ids.long(), ids], 1)
        pad = torch.full_like(ids[:, :1], self.V)
        p1 = torch.cat([pad, ids[:, :-1]], 1)
        p2 = torch.cat([pad, p1[:, :-1]], 1)
        t = torch.stack([ids, p1, p2], -1)[:, p:] + 1              # (B,T,3), 0 değeri yok
        m = self.mult                                              # (nh,3)
        h = (t[..., None, 0] * m[:, 0]) ^ (t[..., None, 1] * m[:, 1])
        h3 = h ^ (t[..., None, 2] * m[:, 2])
        h = torch.where(self.head_n == 3, h3, h)                   # (B,T,nh)
        return (h % self.sizes) + self.offsets

    def forward(self, h: torch.Tensor, ids: torch.Tensor, prev_ids: torch.Tensor | None = None,
                prev_u: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """-> (artık akışa eklenecek y, evrişim geçmişi için u). Kapısızda u = y."""
        B, T = ids.shape
        e = self.tables(self.addresses(ids, prev_ids)).reshape(B, T, -1).to(h.dtype)
        v = self.wv(e)
        if not self.gated:
            return v, v
        k = self.wk(e)
        a = torch.sigmoid((self.nq(h) * self.nk(k)).sum(-1, keepdim=True) / math.sqrt(h.size(-1)))
        u = a * v
        q = 0 if prev_u is None else prev_u.size(1)
        uu = u if not q else torch.cat([prev_u.to(u.dtype), u], 1)
        c = self.conv(F.pad(self.nv(uu).transpose(1, 2), (3 - q, 0))).transpose(1, 2)   # uzunluk = T
        return u + F.silu(c), u
