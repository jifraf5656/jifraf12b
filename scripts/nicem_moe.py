"""JIFRAF faz 2 MoE: banka düzenli uzmanlara (bank.ExpertBank) W3A8 + Hadamard-128 RTN ve GPTQ.

Biçim nicem2b.QLin ile aynı, her uzmanın her matrisine ayrı ayrı uygulanır: ağırlık girdi ekseninde blok-Hadamard ile
döndürülür, grup başı asimetrik 3 bit (grup 128, MSE kırpma ızgarası); uzman girdisi x@H sonra token başı int8 (A8),
ara aktivasyon h@H sonra A8. w1, w3: (H, D) girdi ekseni D; w2: (D, H) girdi ekseni H.

GPTQ (nicem_gptq.gptq çekirdeği) blok blok ve blok içinde sıralı: qkv -> wo -> [w1, w3] -> [w2]. Uzmanın Hessian'ı
yalnız ona yönlendirilen tokenlardan gelir; w2 Hessian'ı zaten nicemlenmiş w1/w3 ile hesaplanır. Router nicemlenmez.

Seyrek uzman sorunu: 64 uzman top-8'de uzman başına ortalama token N*8/64; seyrek seçilen uzman girdi boyutundan
(n_in = D ya da H) az token görür, Hessian'ı rankı eksik olur ve GPTQ o birkaç tokena aşırı uyar. Hiç token görmeyen
uzmanda nicem_gptq.gptq köşegeni sıfır sütunları SIFIRLAR (W[:, olu] = 0), yani uzman tamamen silinir.

Çözüm (yontem='paylas'): zorlanmış yönlendirme ile ortak Hessian ve ona doğru büzülme (shrinkage).
- Zorlama: uzman, katmanın kalibrasyon tokenlarından seçilmiş ortak bir alt kümede (yönlendirmeden bağımsız) koşturulur.
  w1/w3 için zorlanmış girdi katmanın MoE girdisinin kendisidir, yani tüm uzmanlar AYNI Hessian'ı paylaşır
  (H_ortak = E[x x^T], tüm tokenlar; ek ileri geçiş gerektirmez). w2 için uzmanın ara aktivasyonu her uzmanda ayrı
  hesaplanır (zorla_n token).
- Büzülme: H_e = (n_e * H_rota + lam * n_in * H_zorla) / (n_e + lam * n_in), ikisi de token başı ortalama.
  n_e >> n_in olan (sık seçilen) uzmanda yönlendirilmiş istatistik baskın kalır; seyrek uzman zorlanmış istatistiğe
  yaslanır; n_e = 0 olan uzman yalnız zorlanmış Hessian ile nicemlenir (silinmez).
- genislet > 0: zorlanmış küme tüm tokenlar yerine uzmanın router sırasında ilk `genislet` içinde olduğu tokenlar
  (top-k'nin genişletilmiş hali: uzmanın "yakın aday" olduğu girdiler).
yontem='rota': yalnız yönlendirilmiş Hessian (n_e = 0 -> RTN'e düşer). yontem='zorla': yalnız zorlanmış Hessian.

Router işlevi `yonlendir` FineGrainedMoE.forward'ın seçim kuralının kopyasıdır (sigmoid + seçim bias'ı, kapı = seçilen
skorların normu); faz 2 MaxText qwen3_moe (softmax, norm_topk_prob, routed bias) PyTorch'a aktarılınca yalnız bu işlev
değişir. Her ileri geçişte modülün kendi `last_topi`'si ile eşitliği denetlenir.
"""
from __future__ import annotations

import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

import nicem_gptq as ng
from nicem2b import ATT, MLP, QLin, a_nicem, fwht, w_nicem

YONTEM = ("rota", "paylas", "zorla")


# --------------------------------------------------------------------------------------------- yönlendirme
def yonlendir(moe: nn.Module, xf: torch.Tensor, k: int | None = None):
    """FineGrainedMoE.forward ile aynı seçim (preroute ve route_bonus kapalıyken). Dönüş topi (N, k), skor (N, E)."""
    logits = moe.router(xf)
    s = torch.sigmoid(logits.float())
    bias = moe.expert_bias if moe.n_visits == 1 else moe.expert_bias[moe.visit]
    sel = s + bias
    return torch.topk(sel, k or moe.k, dim=-1).indices, sel


def banka_mi(ffn: nn.Module) -> bool:
    return hasattr(ffn, "experts") and hasattr(ffn.experts, "w1") and getattr(ffn.experts, "w1").dim() == 3


# --------------------------------------------------------------------------------------------- nicem banka
class _QView:
    def __init__(self, b: "QBank", e: int):
        self._b, self._e = b, e
        self.qat_alpha, self.group = 0.0, 0

    def __call__(self, x):
        return self._b.expert_forward(self._e, x)


class QBank(nn.Module):
    """Nicemlenmiş uzman bankası. w1, w3: (E, H, D), w2: (E, D, H) Linear düzeninde (döndürülmüş ve çözülmüş).
    nic[e] False olan uzman tam duyarlık yolundan geçer (döndürme yok, A8 yok): seçili uzman deneyleri için."""

    def __init__(self, w1, w3, w2, b1: int, b2: int, abit: int, nic: torch.Tensor | None = None, kod: dict | None = None):
        super().__init__()
        self.E = w1.shape[0]
        self.register_buffer("w1", w1.contiguous())
        self.register_buffer("w3", w3.contiguous())
        self.register_buffer("w2", w2.contiguous())
        # kod: {"s1","z1","s3","z3","s2","z2"} -> (E, satır, G, 1) ızgara (GGUF dışa aktarımı için); nic=False uzmanda anlamsız
        for k, v in (kod or {}).items():
            self.register_buffer(k, v.contiguous())
        self.b1, self.b2, self.abit = b1, b2, abit
        self.register_buffer("nic", torch.ones(self.E, dtype=torch.bool) if nic is None else nic.clone())
        self.qat_alpha, self.group = 0.0, 0

    def __len__(self):
        return self.E

    def __getitem__(self, e):
        return _QView(self, e % self.E)

    def __iter__(self):
        return (self[e] for e in range(self.E))

    def ara(self, e: int, x: torch.Tensor) -> torch.Tensor:
        """Uzman e'nin w2 girdisi (Hadamard ve A8 öncesi) h = silu(x W1) * (x W3)."""
        xf = x.float()
        if bool(self.nic[e]):
            if self.b1:
                xf = fwht(xf, self.b1)
            if self.abit:
                xf = a_nicem(xf, self.abit)
        return F.silu(F.linear(xf, self.w1[e])) * F.linear(xf, self.w3[e])

    def expert_forward(self, e: int, x: torch.Tensor) -> torch.Tensor:
        h = self.ara(e, x)
        if bool(self.nic[e]):
            if self.b2:
                h = fwht(h, self.b2)
            if self.abit:
                h = a_nicem(h, self.abit)
        return F.linear(h, self.w2[e]).to(x.dtype)


def _lin_w(bank) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """ExpertBank -> Linear düzeni (E, H, D), (E, H, D), (E, D, H), float kopya."""
    return (bank.w1.data.transpose(1, 2).float().clone(), bank.w3.data.transpose(1, 2).float().clone(),
            bank.w2.data.transpose(1, 2).float().clone())


def _rtn_mat(W: torch.Tensor, bit: int, blok: int) -> torch.Tensor:
    if blok:
        W = fwht(W, blok)
    return w_nicem(W, bit, 64 if bit <= 2 else 128) if bit < 16 else W


def _rtn_kod(W: torch.Tensor, bit: int, blok: int):
    """_rtn_mat ile aynı sonuç + ızgara: (Q, S, Z), S/Z (o, G, 1). w_nicem ile aynı MSE kırpma seçimi."""
    if blok:
        W = fwht(W, blok)
    grup = 64 if bit <= 2 else 128
    S, Z = ng.grup_param_tum(W, bit, grup)
    o, n = W.shape
    g = W.reshape(o, n // grup, grup)
    Q = ((torch.clamp(torch.round(g / S) + Z, 0, 2 ** bit - 1) - Z) * S).reshape(o, n)
    return Q, S, Z


def _bos_kod(E, o, n, bit):
    G = n // (64 if bit <= 2 else 128)
    return torch.zeros(E, o, G, 1), torch.zeros(E, o, G, 1)


@torch.no_grad()
def banka_rtn(bank, konf, nic: torch.Tensor | None = None) -> QBank:
    """nicem2b.uygula'nın bankadaki karşılığı (her uzman matrisi ayrı QLin gibi)."""
    w1, w3, w2 = _lin_w(bank)
    D, H = w1.shape[2], w1.shape[1]
    b1, b2 = ng.qblok(D, konf[3]), ng.qblok(H, konf[3])
    nic = torch.ones(w1.shape[0], dtype=torch.bool) if nic is None else nic
    E = w1.shape[0]
    kod = {}
    if konf[1] < 16:
        kod["s1"], kod["z1"] = _bos_kod(E, H, D, konf[1])
        kod["s3"], kod["z3"] = _bos_kod(E, H, D, konf[1])
        kod["s2"], kod["z2"] = _bos_kod(E, D, H, konf[1])
    for e in range(E):
        if nic[e]:
            if konf[1] < 16:
                w1[e], kod["s1"][e], kod["z1"][e] = _rtn_kod(w1[e], konf[1], b1)
                w3[e], kod["s3"][e], kod["z3"][e] = _rtn_kod(w3[e], konf[1], b1)
                w2[e], kod["s2"][e], kod["z2"][e] = _rtn_kod(w2[e], konf[1], b2)
            else:
                w1[e], w3[e] = _rtn_mat(w1[e], konf[1], b1), _rtn_mat(w3[e], konf[1], b1)
                w2[e] = _rtn_mat(w2[e], konf[1], b2)
    return QBank(w1, w3, w2, b1, b2, konf[2], nic, kod)


def _bos_mu(lin: nn.Linear) -> bool:
    return lin.weight.numel() == 0


@torch.no_grad()
def rtn_uygula_moe(m, konf, sadece_uzman: dict | None = None):
    """Tüm model RTN: lineerler nicem2b.QLin, bankalar QBank. sadece_uzman={katman: bool (E,)} verilirse yalnız o
    uzmanlar nicemlenir, geri kalan her şey tam duyarlık kalır."""
    for bi, blk in enumerate(m.blocks):
        if sadece_uzman is None:
            for alt, ad, lin in ng.lineerler(blk):
                if not _bos_mu(lin):
                    setattr(alt, ad, QLin(lin, konf[0] if ad in ATT else konf[1], konf[2], konf[3]))
        if banka_mi(blk.ffn):
            nic = None if sadece_uzman is None else sadece_uzman.get(bi)
            if sadece_uzman is not None and nic is None:
                continue
            blk.ffn.experts = banka_rtn(blk.ffn.experts, konf, nic)
    return m


# --------------------------------------------------------------------------------------------- Hessian birikimi
def _girdi(x: torch.Tensor, blok: int, abit: int) -> torch.Tensor:
    """Katmanın gerçekte gördüğü girdi: x@H sonra A8 (float64)."""
    x = x.float()
    if blok:
        x = fwht(x, blok)
    if abit:
        x = a_nicem(x, abit)
    return x.double()


def _buz(Hr, nr, Hf, nf, lam_tok, yontem):
    """Token başı ortalama Hessian'ları birleştir. Dönüş (H, kaynak)."""
    hr = Hr / nr if nr > 0 else None
    hf = Hf / nf if (Hf is not None and nf > 0) else None
    if yontem == "rota" or hf is None:
        return hr, "rota"
    if yontem == "zorla" or hr is None:
        return hf, "zorla"
    a = nr / (nr + lam_tok)
    return a * hr + (1 - a) * hf, "karma"


@torch.no_grad()
def gptq_uygula_moe(m, kalib: torch.Tensor, konf, yontem: str = "paylas", lam: float = 1.0, zorla_n: int = 4096,
                    genislet: int = 0, damp: float = 0.01, B: int = 8, tohum: int = 0,
                    sadece_uzman: dict | None = None, log=print):
    """m: tam duyarlıklı JifrafLM (yerinde değişir; bankalı MoE katmanları + yoğun/ortak uzman lineerleri).
    kalib: (N, T) token. konf: (att_wbit, mlp_wbit, abit, blok). Dönüş (m, istat): istat[katman] = {'n': uzman başı
    yönlendirilmiş token sayısı (E,), 'kaynak': uzman başı Hessian kaynağı listesi}.
    sadece_uzman={katman: bool (E,)}: yalnız bu uzmanlar GPTQ ile nicemlenir, geri kalan her şey tam duyarlık kalır."""
    assert yontem in YONTEM, yontem
    t0 = time.time()
    g = torch.Generator().manual_seed(tohum)
    parcalar = [kalib[i:i + B] for i in range(0, kalib.shape[0], B)]
    h = [m.embed(x) for x in parcalar]
    N_tok = kalib.numel()
    istat = {}

    def ileri(blk, hs):
        for x in hs:
            blk(x, m.rope_cos, m.rope_sin, 0, None)

    for bi, blk in enumerate(m.blocks):
        lin_asama = sadece_uzman is None
        # --- dikkat: nicem_gptq ile aynı (yalnız nn.Linear)
        for asama in (("wq", "wk", "wv"), ("wo",)):
            if lin_asama:
                _lineer_gptq(blk, asama, h, konf, damp, ileri)
        ffn = blk.ffn
        banka = banka_mi(ffn) and (sadece_uzman is None or bi in sadece_uzman)
        nic = None
        if banka:
            nic = (torch.ones(ffn.E, dtype=torch.bool) if sadece_uzman is None else sadece_uzman[bi].clone())
        # --- w1, w3 (yoğun / ortak uzman lineerleri + banka)
        if banka:
            st = _banka_w13(blk, h, konf, yontem, lam, genislet, damp, nic, ileri,
                            lin_asama=lin_asama)
            st2 = _banka_w2(blk, h, konf, yontem, lam, zorla_n, genislet, damp, nic, ileri, N_tok, g,
                            lin_asama=lin_asama)
            istat[bi] = {"n": st["n"], "kaynak_w13": st["kaynak"], "kaynak_w2": st2["kaynak"]}
        elif lin_asama:
            _lineer_gptq(blk, ("w1", "w3"), h, konf, damp, ileri)
            _lineer_gptq(blk, ("w2",), h, konf, damp, ileri)
        h = [blk(x, m.rope_cos, m.rope_sin, 0, None)[0] for x in h]
        if log and (bi == 0 or (bi + 1) % 4 == 0 or bi + 1 == len(m.blocks)):
            log(f"[gptq-moe:{yontem}] blok {bi + 1}/{len(m.blocks)} {time.time() - t0:.0f} sn", flush=True)
    return m, istat


@torch.no_grad()
def _lineer_gptq(blk, asama, h, konf, damp, ileri, sadece_kanca=False):
    """nicem_gptq.gptq_uygula'daki tek aşama (nn.Linear'lar), boş lineerler atlanır. sadece_kanca=True: kanca kur,
    Hessian sözlüğünü döndür (bankayla aynı ileri geçişte toplamak için); çağıran _lineer_bitir'i çağırır."""
    hedef = [(alt, ad, lin) for alt, ad, lin in ng.lineerler(blk, asama) if not _bos_mu(lin)]
    if not hedef:
        return None
    Hs, say, kanc = {}, {}, []
    for alt, ad, lin in hedef:
        wb = konf[0] if ad in ATT else konf[1]
        if wb >= 16:
            continue
        b = ng.qblok(lin.in_features, konf[3])
        key = id(lin)
        Hs[key] = torch.zeros(lin.in_features, lin.in_features, dtype=torch.float64)
        say[key] = 0

        def kanca(mod, inp, out, key=key, b=b):
            x = _girdi(inp[0].detach().reshape(-1, inp[0].shape[-1]), b, konf[2])
            Hs[key] += x.T @ x
            say[key] += x.shape[0]
        kanc.append(lin.register_forward_hook(kanca))
    durum = (hedef, Hs, say, kanc)
    if sadece_kanca:
        return durum
    ileri(blk, h)
    _lineer_bitir(durum, konf, damp)
    return None


def _lineer_bitir(durum, konf, damp):
    if durum is None:
        return
    hedef, Hs, say, kanc = durum
    for k in kanc:
        k.remove()
    for alt, ad, lin in hedef:
        wb = konf[0] if ad in ATT else konf[1]
        if wb >= 16:
            setattr(alt, ad, QLin(lin, wb, konf[2], konf[3]))
            continue
        b = ng.qblok(lin.in_features, konf[3])
        W = lin.weight.data.float()
        if b:
            W = fwht(W, b)
        grup = 64 if wb <= 2 else 128
        Q, S, Z, _ = ng.gptq(W, Hs[id(lin)] / max(say[id(lin)], 1), wb, grup, damp=damp)
        setattr(alt, ad, ng.QLinG.kur(lin, konf[2], konf[3], Q, S, Z, wb, grup))


def _gptq_mat(W, H, bit, damp):
    return _gptq_kod(W, H, bit, damp)[0]


def _gptq_kod(W, H, bit, damp):
    """(Q, S, Z): GPTQ sonucu ve ızgarası."""
    grup = 64 if bit <= 2 else 128
    Q, S, Z, _ = ng.gptq(W, H, bit, grup, damp=damp)
    return Q, S, Z


@torch.no_grad()
def _banka_w13(blk, h, konf, yontem, lam, genislet, damp, nic, ileri, lin_asama=True):
    ffn = blk.ffn
    bank = ffn.experts
    E, D, H = bank.E, bank.d, bank.hidden
    b1 = ng.qblok(D, konf[3])
    Hr = torch.zeros(E, D, D, dtype=torch.float64)
    n = torch.zeros(E, dtype=torch.long)
    ort = {"H": torch.zeros(D, D, dtype=torch.float64), "n": 0}
    Hg = torch.zeros(E, D, D, dtype=torch.float64) if genislet else None
    ng_ = torch.zeros(E, dtype=torch.long)

    def kanca(mod, inp):
        xf = inp[0].detach().reshape(-1, inp[0].shape[-1])
        topi, sel = yonlendir(mod, xf)
        x = _girdi(xf, b1, konf[2])
        ort["H"] += x.T @ x
        ort["n"] += x.shape[0]
        for e in range(E):
            if not nic[e]:
                continue
            idx = (topi == e).any(-1).nonzero().squeeze(-1)
            if idx.numel():
                xe = x[idx]
                Hr[e] += xe.T @ xe
                n[e] += idx.numel()
        if genislet:
            topg = torch.topk(sel, genislet, dim=-1).indices
            for e in range(E):
                if nic[e]:
                    idx = (topg == e).any(-1).nonzero().squeeze(-1)
                    if idx.numel():
                        Hg[e] += x[idx].T @ x[idx]
                        ng_[e] += idx.numel()

    def denet(mod, inp, out):
        xf = inp[0].detach().reshape(-1, inp[0].shape[-1])
        assert torch.equal(yonlendir(mod, xf)[0], mod.last_topi), "yonlendir modülün seçimiyle uyuşmuyor"

    k1 = ffn.register_forward_pre_hook(kanca)
    k2 = ffn.register_forward_hook(denet)
    durum = _lineer_gptq(blk, ("w1", "w3"), h, konf, damp, ileri, sadece_kanca=True) if lin_asama else None
    ileri(blk, h)
    k1.remove(); k2.remove()
    _lineer_bitir(durum, konf, damp)

    w1, w3, w2 = _lin_w(bank)
    b2 = ng.qblok(H, konf[3])
    kod = {}
    kod["s1"], kod["z1"] = _bos_kod(E, H, D, konf[1])
    kod["s3"], kod["z3"] = _bos_kod(E, H, D, konf[1])
    kod["s2"], kod["z2"] = _bos_kod(E, D, H, konf[1])
    kaynak = []
    for e in range(E):
        if not nic[e]:
            kaynak.append("fp")
            continue
        Hf, nf = (Hg[e], int(ng_[e])) if genislet else (ort["H"], ort["n"])
        He, kay = _buz(Hr[e], int(n[e]), Hf, nf, lam * D, yontem)
        for W, ks in ((w1, "1"), (w3, "3")):
            if He is None:                       # rota ve hiç token yok: GPTQ uzmanı silerdi -> RTN
                W[e], kod["s" + ks][e], kod["z" + ks][e] = _rtn_kod(W[e], konf[1], b1)
            else:
                W[e], kod["s" + ks][e], kod["z" + ks][e] = _gptq_kod(fwht(W[e], b1) if b1 else W[e], He, konf[1], damp)
        kaynak.append(kay if He is not None else "rtn")
    # w2 şimdilik döndürülmüş tam duyarlık (A8 girdisiyle); _banka_w2 nicemler
    for e in range(E):
        if nic[e] and b2:
            w2[e] = fwht(w2[e], b2)
    ffn.experts = QBank(w1, w3, w2, b1, b2, konf[2], nic, kod)
    ffn._kaynak_bank = bank                     # w2'nin özgün (döndürülmemiş) hali için
    return {"n": n.tolist(), "kaynak": kaynak}


@torch.no_grad()
def _banka_w2(blk, h, konf, yontem, lam, zorla_n, genislet, damp, nic, ileri, N_tok, g, lin_asama=True):
    ffn = blk.ffn
    qb: QBank = ffn.experts
    E, H = qb.E, qb.w1.shape[1]
    b2 = qb.b2
    Hr = torch.zeros(E, H, H, dtype=torch.float64)
    n = torch.zeros(E, dtype=torch.long)
    Hf = torch.zeros(E, H, H, dtype=torch.float64)
    nf = torch.zeros(E, dtype=torch.long)
    zorla_gerek = yontem != "rota"
    oran = min(1.0, zorla_n / max(N_tok, 1))

    def kanca(mod, inp):
        xf = inp[0].detach().reshape(-1, inp[0].shape[-1])
        topi, sel = yonlendir(mod, xf)
        if zorla_gerek and not genislet:
            k = max(1, round(oran * xf.shape[0]))
            zidx = torch.randperm(xf.shape[0], generator=g)[:k]
        topg = torch.topk(sel, genislet, dim=-1).indices if (zorla_gerek and genislet) else None
        for e in range(E):
            if not nic[e]:
                continue
            idx = (topi == e).any(-1).nonzero().squeeze(-1)
            if idx.numel():
                he = _girdi(qb.ara(e, xf[idx]), b2, konf[2])
                Hr[e] += he.T @ he
                n[e] += idx.numel()
            if zorla_gerek:
                zi = zidx if topg is None else (topg == e).any(-1).nonzero().squeeze(-1)
                if zi.numel():
                    hz = _girdi(qb.ara(e, xf[zi]), b2, konf[2])
                    Hf[e] += hz.T @ hz
                    nf[e] += zi.numel()

    k1 = ffn.register_forward_pre_hook(kanca)
    durum = _lineer_gptq(blk, ("w2",), h, konf, damp, ileri, sadece_kanca=True) if lin_asama else None
    ileri(blk, h)
    k1.remove()
    _lineer_bitir(durum, konf, damp)

    bank = ffn._kaynak_bank
    del ffn._kaynak_bank
    w2 = bank.w2.data.transpose(1, 2).float().clone()        # (E, D, H) özgün
    kaynak = []
    for e in range(E):
        if not nic[e]:
            kaynak.append("fp")
            continue
        He, kay = _buz(Hr[e], int(n[e]), Hf[e] if zorla_gerek else None, int(nf[e]), lam * H, yontem)
        if He is None:
            qb.w2[e], qb.s2[e], qb.z2[e] = _rtn_kod(w2[e], konf[1], b2)
            kaynak.append("rtn")
        else:
            qb.w2[e], qb.s2[e], qb.z2[e] = _gptq_kod(fwht(w2[e], b2) if b2 else w2[e], He, konf[1], damp)
            kaynak.append(kay)
    return {"n": n.tolist(), "kaynak": kaynak}


# --------------------------------------------------------------------------------------------- ölçüler
@torch.no_grad()
def kalib_sayim(m, kalib: torch.Tensor, B: int = 8) -> dict:
    """Tam duyarlıklı modelde katman başına uzman başı yönlendirilmiş token sayısı (kalibrasyon kümesinde)."""
    say = {}
    kanc = []
    for bi, blk in enumerate(m.blocks):
        if not banka_mi(blk.ffn):
            continue
        say[bi] = torch.zeros(blk.ffn.E, dtype=torch.long)

        def k(mod, inp, out, bi=bi):
            say[bi] += torch.bincount(mod.last_topi.reshape(-1), minlength=mod.E)
        kanc.append(blk.ffn.register_forward_hook(k))
    for i in range(0, kalib.shape[0], B):
        m.hidden(kalib[i:i + B])
    for k in kanc:
        k.remove()
    return say


@torch.no_grad()
def uzman_hata(m_fp, m_q, x: torch.Tensor, B: int = 8) -> dict:
    """Ayrık (görülmemiş) tokenlarda uzman başı göreli çıktı hatası. Girdi ve yönlendirme tam duyarlıklı modelden
    alınır (katman yerel ölçü): hata[katman] = (E,) sum||f_q(x)-f(x)||^2 / sum||f(x)||^2, n[katman] (E,) token."""
    girdi = {}
    kanc = []
    for bi, blk in enumerate(m_fp.blocks):
        if banka_mi(blk.ffn):
            girdi[bi] = []

            def k(mod, inp, out, bi=bi):
                girdi[bi].append((inp[0].detach().reshape(-1, inp[0].shape[-1]), mod.last_topi.clone()))
            kanc.append(blk.ffn.register_forward_hook(k))
    for i in range(0, x.shape[0], B):
        m_fp.hidden(x[i:i + B])
    for k in kanc:
        k.remove()
    out = {}
    for bi, parca in girdi.items():
        fb, qb = m_fp.blocks[bi].ffn.experts, m_q.blocks[bi].ffn.experts
        E = fb.E
        pay, payda, n = torch.zeros(E, dtype=torch.float64), torch.zeros(E, dtype=torch.float64), torch.zeros(E, dtype=torch.long)
        for xf, topi in parca:
            for e in range(E):
                idx = (topi == e).any(-1).nonzero().squeeze(-1)
                if not idx.numel():
                    continue
                y = fb.expert_forward(e, xf[idx]).double()
                yq = qb.expert_forward(e, xf[idx]).double() if hasattr(qb, "expert_forward") else y
                pay[e] += ((yq - y) ** 2).sum()
                payda[e] += (y ** 2).sum()
                n[e] += idx.numel()
        out[bi] = {"hata": (pay / payda.clamp_min(1e-30)).tolist(), "n": n.tolist()}
    return out
