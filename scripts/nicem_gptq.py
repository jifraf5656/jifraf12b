"""JIFRAF-2B W3A8 + Hadamard-128 nicemleme: GPTQ ve kısa QAT (nicem2b.py ile aynı biçim ve aynı ölçü).

Biçim (nicem2b.QLin ile birebir): ağırlık girdi ekseninde blok-Hadamard ile döndürülür (W@H), sonra grup başı
ASİMETRİK 3 bit (grup 128, MSE kırpma ızgarası 0,70-1,00); aktivasyon x@H sonrası token başı simetrik int8 absmax.
Gömme ve lm_head tam duyarlık kalır.

- RTN  : nicem2b.w_nicem (yuvarla, en yakın ızgara noktası).
- GPTQ : katman katman, blok içinde "gerçek sıralı" (qkv -> wo -> w1,w3 -> w2), önceki katmanlar zaten nicemlenmiş
         girdilerle Hessian (H = E[x x^T], x = A8(x@H), yani katmanın gerçekte gördüğü girdi). Grup parametreleri
         grubun başında, hata ile güncellenmiş ağırlıktan, aynı MSE kırpma ızgarasıyla seçilir. %1 sönüm.
- QAT  : GPTQ çıktısından başlar. Gizli ağırlık + grup ölçeği öğrenilir (STE yuvarlama, A8 de STE ile döngüde),
         kayıp: tam duyarlıklı öğretmenin logitlerine KL (bilgi damıtma). --qat-param olcek: yalnız ölçekler
         (büyük modelde CPU/bellek dostu), hepsi: ağırlık + ölçek.

MoE notu: nicem2b.uygula gibi yalnız nn.Linear olan wq/wk/wv/wo/w1/w2/w3 nicemlenir. Banka düzenli uzmanlar
(bank.py, nn.Linear değil) dokunulmadan kalır; yoğun faz 1 kaydı ve paylaşılan uzman için tam kapsam.
Banka uzmanları için uzman başına GPTQ ve seyrek uzman çözümü: scripts/nicem_moe.py (rapor: raporlar/nicem_moe_gptq.md).
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nicem2b import ATT, MLP, QLin, a_nicem, fwht, w_nicem

KIRP = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7)          # nicem2b.w_nicem ile aynı ızgara
ASAMA = (("wq", "wk", "wv"), ("wo",), ("w1", "w3"), ("w2",))


# --------------------------------------------------------------------------------------------- yardımcılar
def lineerler(blk: nn.Module, adlar=ATT + MLP):
    """nicem2b.uygula ile aynı gezinme: (ebeveyn, ad, nn.Linear) üçlüleri."""
    out = []
    for alt in blk.modules():
        for ad in adlar:
            lin = getattr(alt, ad, None)
            if isinstance(lin, nn.Linear):
                out.append((alt, ad, lin))
    return out


def qblok(n_in: int, blok: int) -> int:
    """QLin ile aynı Hadamard blok seçimi."""
    if not blok:
        return 0
    return min(blok, n_in) if n_in % blok == 0 else 128


def grup_param(g: torch.Tensor, bit: int, kirp=KIRP):
    """g (o, gs): asimetrik ölçek/sıfır, MSE kırpma ızgarası. Dönüş s, z (o, 1)."""
    q = 2 ** bit - 1
    mn0, mx0 = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    bs = bz = be = None
    for c in kirp:
        mn, mx = mn0 * c, mx0 * c
        s = ((mx - mn) / q).clamp_min(1e-8)
        z = torch.round(-mn / s)
        r = (torch.clamp(torch.round(g / s) + z, 0, q) - z) * s
        e = ((r - g) ** 2).sum(-1, keepdim=True)
        if bs is None:
            bs, bz, be = s, z, e
        else:
            m = e < be
            bs, bz, be = torch.where(m, s, bs), torch.where(m, z, bz), torch.where(m, e, be)
    return bs, bz


def grup_param_tum(w: torch.Tensor, bit: int, grup: int):
    """Tüm ağırlık için (o, G, 1) ölçek/sıfır (RTN ile aynı seçim)."""
    o, i = w.shape
    g = w.reshape(o, i // grup, grup)
    s, z = grup_param(g.reshape(-1, grup), bit)
    return s.reshape(o, i // grup, 1), z.reshape(o, i // grup, 1)


# --------------------------------------------------------------------------------------------- GPTQ çekirdeği
@torch.no_grad()
def gptq(W: torch.Tensor, H: torch.Tensor, bit: int, grup: int, damp: float = 0.01, act_order: bool = False):
    """W (o, n) döndürülmüş ağırlık, H (n, n). Dönüş: Q (o, n) çözülmüş nicem ağırlık, S, Z (o, G, 1), ağırlıklı hata."""
    W = W.clone().float()
    H = H.clone().double()
    o, n = W.shape
    assert n % grup == 0, (n, grup)
    G = n // grup
    qm = 2 ** bit - 1
    olu = torch.diag(H) == 0
    H[olu, olu] = 1.0
    W[:, olu] = 0.0
    S = torch.empty(o, G, 1)
    Z = torch.empty(o, G, 1)
    if act_order:  # sabit gruplar: parametreler özgün sütun düzeninde önceden seçilir
        S, Z = grup_param_tum(W, bit, grup)
        perm = torch.argsort(torch.diag(H), descending=True)
        W, H = W[:, perm], H[perm][:, perm]
        gid = perm // grup
    else:
        perm, gid = None, None
    H += damp * torch.mean(torch.diag(H)) * torch.eye(n, dtype=H.dtype)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True).float()
    Q = torch.zeros_like(W)
    kayip = torch.zeros(o)
    for i1 in range(0, n, grup):           # blok = grup (lazy batch güncellemesi grup sınırlarında)
        i2 = i1 + grup
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        E1 = torch.zeros_like(W1)
        Hi = Hinv[i1:i2, i1:i2]
        if not act_order:
            s, z = grup_param(W1, bit)
            S[:, i1 // grup], Z[:, i1 // grup] = s, z
        for i in range(grup):
            w = W1[:, i]
            d = Hi[i, i]
            if act_order:
                s, z = S[:, gid[i1 + i]], Z[:, gid[i1 + i]]
            q = (torch.clamp(torch.round(w.unsqueeze(1) / s) + z, 0, qm) - z) * s
            q = q.squeeze(1)
            Q1[:, i] = q
            e = (w - q) / d
            kayip += (w - q) ** 2 / d ** 2 / 2
            W1[:, i:] -= e.unsqueeze(1) @ Hi[i, i:].unsqueeze(0)
            E1[:, i] = e
        Q[:, i1:i2] = Q1
        W[:, i2:] -= E1 @ Hinv[i1:i2, i2:]
    if act_order:
        ters = torch.argsort(perm)
        Q = Q[:, ters]
    return Q, S, Z, float(kayip.sum())


class QLinG(QLin):
    """QLin + öğrenilebilir QAT için ızgara parametreleri (s, z). İleri geçiş QLin ile aynı."""

    @classmethod
    def kur(cls, lin: nn.Linear, abit: int, blok: int, Q, S, Z, bit: int, grup: int):
        q = cls(lin, 16, abit, blok)       # yalnız döndürme; ağırlığı aşağıda GPTQ ile değiştir
        q.w.copy_(Q)
        q.register_buffer("s", S.clone())
        q.register_buffer("z", Z.clone())
        q.bit, q.grup = bit, grup
        return q


def _kalib_parcalari(X: torch.Tensor, B: int):
    for i in range(0, X.shape[0], B):
        yield X[i:i + B]


@torch.no_grad()
def gptq_uygula(m, kalib: torch.Tensor, konf, act_order: bool = False, damp: float = 0.01, B: int = 8, log=print):
    """m: tam duyarlıklı JifrafLM (yerinde değişir). kalib: (N, T) token. konf: (att_wbit, mlp_wbit, abit, blok)."""
    t0 = time.time()
    h = torch.cat([m.embed(x) for x in _kalib_parcalari(kalib, B)])
    blocks = m.blocks
    for bi, blk in enumerate(blocks):
        for asama in ASAMA:
            hedef = lineerler(blk, asama)
            if not hedef:
                continue
            Hs, say, kanc = {}, {}, []
            for alt, ad, lin in hedef:
                wb = konf[0] if ad in ATT else konf[1]
                if wb >= 16:
                    continue
                b = qblok(lin.in_features, konf[3])
                key = id(lin)
                Hs[key] = torch.zeros(lin.in_features, lin.in_features, dtype=torch.float64)
                say[key] = 0

                def kanca(mod, inp, out, key=key, b=b):
                    x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                    if b:
                        x = fwht(x, b)
                    if konf[2]:
                        x = a_nicem(x, konf[2])
                    x = x.double()
                    Hs[key] += x.T @ x
                    say[key] += x.shape[0]
                kanc.append(lin.register_forward_hook(kanca))
            for x in _kalib_parcalari(h, B):
                blk(x, m.rope_cos, m.rope_sin, 0, None)
            for k in kanc:
                k.remove()
            for alt, ad, lin in hedef:
                wb = konf[0] if ad in ATT else konf[1]
                if wb >= 16:
                    setattr(alt, ad, QLin(lin, wb, konf[2], konf[3]))
                    continue
                b = qblok(lin.in_features, konf[3])
                W = lin.weight.data.float()
                if b:
                    W = fwht(W, b)
                grup = 64 if wb <= 2 else 128
                Hm = Hs[id(lin)] / max(say[id(lin)], 1)
                Q, S, Z, e = gptq(W, Hm, wb, grup, damp=damp, act_order=act_order)
                setattr(alt, ad, QLinG.kur(lin, konf[2], konf[3], Q, S, Z, wb, grup))
        h = torch.cat([blk(x, m.rope_cos, m.rope_sin, 0, None)[0] for x in _kalib_parcalari(h, B)])
        if log and (bi == 0 or (bi + 1) % 4 == 0 or bi + 1 == len(blocks)):
            log(f"[gptq] blok {bi + 1}/{len(blocks)} {time.time() - t0:.0f} sn", flush=True)
    return m


@torch.no_grad()
def rtn_uygula(m, konf):
    """nicem2b.uygula ile aynı RTN, ama QAT için s/z de tutan QLinG ile."""
    for blk in m.blocks:
        for alt, ad, lin in lineerler(blk):
            wb = konf[0] if ad in ATT else konf[1]
            if wb >= 16:
                setattr(alt, ad, QLin(lin, wb, konf[2], konf[3]))
                continue
            grup = 64 if wb <= 2 else 128
            b = qblok(lin.in_features, konf[3])
            W = lin.weight.data.float()
            if b:
                W = fwht(W, b)
            Q = w_nicem(W, wb, grup)
            S, Z = grup_param_tum(W, wb, grup)
            setattr(alt, ad, QLinG.kur(lin, konf[2], konf[3], Q, S, Z, wb, grup))
    return m


# --------------------------------------------------------------------------------------------- kısa QAT
class QLinQAT(nn.Module):
    """Eğitilebilir nicem lineer: gizli ağırlık w (döndürülmüş uzayda) + grup ölçeği s; z sabit tam sayı.
    Wq = (clamp(round_ste(w/s) + z, 0, 2^b-1) - z) * s ; A8 de STE ile. Başlangıçta ileri geçiş QLinG ile aynı."""

    def __init__(self, q: QLinG, w_egit: bool):
        super().__init__()
        self.blok, self.abit, self.bit, self.grup = q.blok, q.abit, q.bit, q.grup
        self.w = nn.Parameter(q.w.clone(), requires_grad=w_egit)
        self.s = nn.Parameter(q.s.clone())
        self.register_buffer("z", q.z.clone())

    def wq(self) -> torch.Tensor:
        o, n = self.w.shape
        g = self.w.view(o, n // self.grup, self.grup)
        t = g / self.s
        r = t + (torch.round(t) - t).detach()
        q = torch.clamp(r + self.z, 0, 2 ** self.bit - 1)
        return ((q - self.z) * self.s).view(o, n)

    def forward(self, x):
        if self.blok:
            x = fwht(x.float(), self.blok)
        if self.abit:
            x = x + (a_nicem(x, self.abit) - x).detach()
        return F.linear(x, self.wq())

    @torch.no_grad()
    def don(self) -> QLin:
        # QLinG olarak döner: ızgara (s, z) saklanır (GGUF dışa aktarımı tam sayı kodlarını buradan geri kurar)
        q = QLinG.__new__(QLinG)
        nn.Module.__init__(q)
        q.blok, q.abit = self.blok, self.abit
        q.register_buffer("w", self.wq().detach().clone())
        q.register_buffer("s", self.s.detach().clone())
        q.register_buffer("z", self.z.detach().clone())
        q.bit, q.grup = self.bit, self.grup
        return q


def qat_uygula(ogrenci, ogretmen, veri, adim: int = 200, B: int = 8, lr_w: float = 2e-5, lr_s: float = 1e-4,
               param: str = "hepsi", sicaklik: float = 1.0, log=print, tohum: int = 0):
    """ogrenci: QLinG'li model (GPTQ ya da RTN sonrası). veri: (N, T) token. KL(öğretmen || öğrenci) ile kısa QAT.
    Gömme, normlar ve lm_head donuk. Kosinüs lr, 5% ısınma. Bitince QLinQAT -> QLin (sabit ağırlık) dönüşür."""
    torch.manual_seed(tohum)
    for p in ogrenci.parameters():
        p.requires_grad_(False)
    qmods = []
    for blk in ogrenci.blocks:
        for alt in list(blk.modules()):
            for ad in ATT + MLP:
                q = getattr(alt, ad, None)
                if isinstance(q, QLinG):
                    yeni = QLinQAT(q, w_egit=(param == "hepsi"))
                    setattr(alt, ad, yeni)
                    qmods.append(yeni)
    gruplar = [{"params": [q.s for q in qmods], "lr": lr_s}]
    if param == "hepsi":
        gruplar.append({"params": [q.w for q in qmods], "lr": lr_w})
    opt = torch.optim.AdamW(gruplar, betas=(0.9, 0.95), weight_decay=0.0)
    taban = [g["lr"] for g in opt.param_groups]
    isin = max(1, adim // 20)
    ogretmen.eval()
    g = torch.Generator().manual_seed(tohum)
    t0 = time.time()
    ort = None
    for s in range(adim):
        k = s / isin if s < isin else 0.5 * (1 + math.cos(math.pi * (s - isin) / max(1, adim - isin)))
        for pg, lr0 in zip(opt.param_groups, taban):
            pg["lr"] = lr0 * k
        idx = torch.randint(0, veri.shape[0], (B,), generator=g)
        x = veri[idx]
        with torch.no_grad():
            tl = ogretmen.final_logits(ogretmen.hidden(x)).float() / sicaklik
        sl = ogrenci.final_logits(ogrenci.hidden(x)).float() / sicaklik
        kl = F.kl_div(F.log_softmax(sl, -1).flatten(0, 1), F.log_softmax(tl, -1).flatten(0, 1),
                      log_target=True, reduction="batchmean") * sicaklik ** 2
        opt.zero_grad(set_to_none=True)
        kl.backward()
        torch.nn.utils.clip_grad_norm_([p for pg in gruplar for p in pg["params"]], 1.0)
        opt.step()
        with torch.no_grad():
            for q in qmods:
                q.s.clamp_(min=1e-8)
        ort = kl.item() if ort is None else 0.95 * ort + 0.05 * kl.item()
        if log and (s == 0 or (s + 1) % max(1, adim // 10) == 0):
            log(f"[qat] adım {s + 1}/{adim} KL {ort:.4f} {time.time() - t0:.0f} sn", flush=True)
    for blk in ogrenci.blocks:
        for alt in list(blk.modules()):
            for ad in ATT + MLP:
                q = getattr(alt, ad, None)
                if isinstance(q, QLinQAT):
                    setattr(alt, ad, q.don())
    return ogrenci.eval()


# --------------------------------------------------------------------------------------------- ölçü
def bpb_olc(m, docs, sep, bayt, ref_nll=None, rtn_nll=None, B=4, pencere=1024, adim=512, tohum=0):
    """nicem2b.main ile aynı ölçü: eq0.kayan_olc, belge düzeyi eşli bootstrap %95 (2000 örnek)."""
    import eq0
    r = eq0.kayan_olc(m, docs, sep, torch.device("cpu"), torch.float32, None, pencere=pencere, adim=adim, B=B)
    nll = np.asarray(r["nll"], dtype=np.float64)
    out = {"bpb": round(nll.sum() / math.log(2) / bayt.sum(), 4)}

    def fark(ref, ad):
        rng = np.random.default_rng(tohum)
        d = (nll - ref) / math.log(2)
        bs = [d[i].sum() / bayt[i].sum() for i in (rng.integers(0, len(d), len(d)) for _ in range(2000))]
        out[ad] = round(d.sum() / bayt.sum(), 4)
        out[ad + "_aralik95"] = [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]

    if ref_nll is not None:
        fark(ref_nll, "d_bpb")
    if rtn_nll is not None:
        fark(rtn_nll, "d_rtn")
    return out, nll
