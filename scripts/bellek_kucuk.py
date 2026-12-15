"""12B eğitim belleği için iki yolun küçük modelde karşılaştırması (CPU, PyTorch).

Soru: 12B'nin tam eğitim durumu Kaggle v5e-8'e sığmıyor. İki yoldan hangisi kararlı ve kayıpsız?
  (a) ağırlık, gradyan ve momentum bf16 (MaxText weight_dtype=bfloat16, mu_dtype=bfloat16), Muon ile
  (b) yönlendirilen uzmanlar (ve router) dondurulmuş; yalnız dikkat ve ortak uzman eğitiliyor (fp32)

Kurulum (12B'nin kendisiyle aynı yol: önce tohum, sonra devam eğitimi):
  Evre 0 (tohum): küçük JifrafLM-MoE (ortak uzman + ince uzmanlar, sigmoid router + kayıpsız denge bias'ı)
      fp32 Muon ile sıfırdan eğitilir. Uzmanların dondurulabilmesi için önce eğitilmiş olmaları gerekir;
      12B'de bu rolü Qwen tohumu / budanmış Qwen3-30B-A3B / önceki faz oynar.
  Evre 1 (devam): tohumdan, ayrık yeni veriyle, faz 2 ayarlarıyla (Muon lr 1e-4, WSD %1 ısınma, son %20
      sönüm, son lr 0,1x, consistent_rms 0,2, Muon wd 0,1, Adam kolu b2 0,95 wd 0, gradyan kırpma 1,0)
      şu rejimler koşar:
        ref     : bugünkü faz 2 ayarı: fp32 ağırlık + fp32 gradyan + bf16 momentum (mu_dtype=bfloat16)
        a_yakin : (a) her şey bf16, güncelleme en yakına yuvarlanır (MaxText varsayılanı, ana kopya yok)
        a_sr    : (a) aynı, güncelleme bf16'ya rastgele yuvarlanır (MaxText param_update_stochastic_rounding)
        b       : (b) fp32, uzmanlar + router + denge bias'ı donuk; dikkat (q/k normları dahil) ve ortak uzman eğitilir
      İleri geçiş her rejimde bf16 autocast (MaxText dtype=bfloat16 gibi). Optimizasyon optax muon'u izler:
      mu = b*mu + (1-b)*g, Nesterov, Newton-Schulz (5 adım, aynı katsayılar) promote(g, mu) türünde, RMS 0,2'ye
      ölçek, ayrık ağırlık çürümesi. Uzmanlar uzman başına ortogonalleştirilir (MaxText gibi). Router Muon'da
      (muon_include_routers=true). Gömme, lm_head ve normlar Adam kolunda (nu ağırlık türünde, optax gibi).

Ölçülenler: ayrık değerlendirme kümesinde bpb (bayt başına bit, bayt düzeyi sözlük), eğitim kaybı, kayıp sıçraması
(200 adımlık EMA'yı aşma), gradyan normu, NaN/inf, router yükü (ölü uzman, en yüklü/ortalama), (a)'da yuvarlamada
kaybolan güncelleme oranı, ağırlık RMS'i ve göreli adım boyu.

Kullanım:
  python scripts/bellek_kucuk.py --jsonl veri1.jsonl veri2.jsonl --out OUT [--adim0 1200] [--adim1 800] \
      [--rejim ref,a_yakin,a_sr,b] [--tohumlar 0,1]
Paket (jifraf12b/) içe aktarılamazsa kaggle/jifraf2b_faz2.py içindeki CODE_B64 paketinden geçici dizine çıkarılır.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import random
import re
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

KOK = Path(__file__).resolve().parent.parent


def paket_yukle():
    try:
        import jifraf12b  # noqa: F401
        return
    except ImportError:
        pass
    src = (KOK / "kaggle" / "jifraf2b_faz2.py").read_text(encoding="utf-8")
    m = re.search(r"CODE_B64\s*=\s*'([^']+)'", src)
    hedef = Path(tempfile.mkdtemp(prefix="jifraf_paket_"))
    zipfile.ZipFile(io.BytesIO(base64.b64decode(m.group(1)))).extractall(hedef)
    sys.path.insert(0, str(hedef))


paket_yukle()
from jifraf12b import JifrafConfig, JifrafLM  # noqa: E402

SEP = 256
LN2 = math.log(2)


# ---------------------------------------------------------------- veri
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
                t = "\n".join(str(r.get(k, "")) for k in ("soru", "ifade_a", "ifade_b", "referans", "pasaj") if r.get(k))
            if len(t.encode("utf-8")) >= 64:
                out.append(t)
    return sorted(set(out))


def akis(docs):
    a = []
    for d in docs:
        a.append(SEP)
        a.extend(d.encode("utf-8"))
    return torch.tensor(a, dtype=torch.long)


def parti(a, B, T, g):
    i = torch.randint(0, len(a) - T - 1, (B,), generator=g)
    x = torch.stack([a[j:j + T + 1] for j in i.tolist()])
    return x[:, :-1], x[:, 1:]


# ---------------------------------------------------------------- model
def kucuk_cfg(a) -> JifrafConfig:
    # 12B oranları (jifraf12b(): 24 katman/4 yoğun, GQA 5:1, 64 uzman top-4, d_expert/d 0,43, ortak = 2 x d_expert),
    # CPU'ya sığacak boyutta. Uzmanlar parametrelerin ~%80'i (12B: %89).
    return JifrafConfig(
        name="bellek_kucuk", vocab_size=SEP + 1, d_model=a.d, n_layers=a.L, n_dense_layers=1,
        n_q_heads=a.d // 64, n_kv_heads=1, head_dim=64, d_dense_ffn=4 * a.d,
        n_experts=a.E, top_k=a.k, d_expert=a.dexp, d_shared=2 * a.dexp, exit_layer=1,
        max_seq_len=max(1024, a.T), tie_embeddings=False, exit_weight=0.0, exit_sample_frac=0.02,
        moe_impl="grouped", aux_alpha=1e-4, z_alpha=1e-3, bias_update_rate=1e-3)


def grup_ayir(m: JifrafLM):
    """(ad, param, tür, uzman_mi). tür: muon (2B gizli matris, router dahil) | adam (gömme, lm_head, normlar)."""
    out = []
    for n, p in m.named_parameters():
        if p.dim() == 2 and not (n.startswith("embed") or n.startswith("lm_head")):
            tur = "muon"
        else:
            tur = "adam"
        uzman = ".ffn.experts." in n
        router = ".ffn.router." in n
        out.append((n, p, tur, uzman, router))
    return out


def egitilir_mi(rejim: str, n: str, uzman: bool, router: bool) -> bool:
    if rejim != "b":
        return True
    # (b): yalnız dikkat (wq/wk/wv/wo + q/k normları) ve ortak uzman eğitilir
    return ".attn." in n or ".ffn.shared." in n


# ---------------------------------------------------------------- optimizasyon (optax muon / adam'ı izler)
def newton_schulz(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G
    tall = X.size(-2) > X.size(-1)
    if tall:
        X = X.transpose(-2, -1)
    X = X / (X.norm() + eps).to(X.dtype)
    for _ in range(steps):
        A = X @ X.transpose(-2, -1)
        Bm = b * A + c * (A @ A)
        X = a * X + Bm @ X
    if tall:
        X = X.transpose(-2, -1)
    return X


def sr_bf16(x: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """fp32 -> bf16 rastgele yuvarlama (yansız): alt 16 bite tekdüze gürültü ekle, kes."""
    xi = x.float().contiguous().view(torch.int32)
    r = torch.randint(0, 1 << 16, x.shape, generator=g, dtype=torch.int32)
    y = ((xi + r) & -65536).view(torch.float32)
    return y.to(torch.bfloat16)


class Opt:
    def __init__(self, params, lr_fn, rejim, mu_dtype=torch.bfloat16, beta=0.95, wd=0.1, rms=0.2,
                 b1=0.9, b2=0.95, eps=1e-8, tohum=0):
        self.P = params  # list of (ad, p, tür)
        self.lr_fn, self.rejim = lr_fn, rejim
        self.beta, self.wd, self.rms, self.b1, self.b2, self.eps = beta, wd, rms, b1, b2, eps
        self.st = {}
        for n, p, tur in self.P:
            if tur == "muon":
                self.st[n] = {"mu": torch.zeros_like(p, dtype=mu_dtype)}
            else:
                self.st[n] = {"mu": torch.zeros_like(p, dtype=mu_dtype), "nu": torch.zeros_like(p)}  # nu: ağırlık türü
        self.t = 0
        self.g = torch.Generator().manual_seed(1000 + tohum)
        self.kayip_oran = []   # (a): sıfır olmayan güncellemesi yuvarlamada kaybolan eleman oranı (Muon matrisleri)
        self.goreli = []       # ||ΔW|| / ||W|| (Muon matrisleri, ortalama)

    @torch.no_grad()
    def step(self, olc=False):
        self.t += 1
        lr = self.lr_fn(self.t)
        kay, top, gor = 0, 0, []
        for n, p, tur in self.P:
            if p.grad is None:
                continue
            g = p.grad
            s = self.st[n]
            if tur == "muon":
                mu = s["mu"]
                ct = torch.promote_types(g.dtype, mu.dtype)
                mu_new = self.beta * mu.to(ct) + (1 - self.beta) * g.to(ct)
                mu_hat = self.beta * mu_new + (1 - self.beta) * g.to(ct)          # Nesterov
                O = newton_schulz(mu_hat)
                O = O * (self.rms * math.sqrt(max(p.shape)))                       # consistent_rms
                u = -lr * (O.to(ct) + self.wd * p.to(ct))
                s["mu"] = mu_new.to(mu.dtype)
            else:
                mu, nu = s["mu"], s["nu"]
                ct = torch.promote_types(g.dtype, mu.dtype)
                m_new = self.b1 * mu.to(ct) + (1 - self.b1) * g.to(ct)
                v_new = self.b2 * nu.to(torch.promote_types(g.dtype, nu.dtype)) + (1 - self.b2) * g.to(ct) ** 2
                mh = m_new / (1 - self.b1 ** self.t)
                vh = v_new / (1 - self.b2 ** self.t)
                u = -lr * (mh / (vh.sqrt() + self.eps))                            # adam_weight_decay=0
                s["mu"], s["nu"] = m_new.to(mu.dtype), v_new.to(nu.dtype)
            yeni32 = p.float() + u.float()
            if p.dtype == torch.bfloat16:
                yeni = sr_bf16(yeni32, self.g) if self.rejim == "a_sr" else yeni32.to(torch.bfloat16)
            else:
                yeni = yeni32
            if olc and tur == "muon":
                nz = u != 0
                kay += int(((yeni == p) & nz).sum())
                top += int(nz.sum())
                gor.append(float((yeni.float() - p.float()).norm() / p.float().norm().clamp_min(1e-12)))
            p.copy_(yeni)
        if olc:
            self.kayip_oran.append(kay / max(1, top))
            self.goreli.append(float(np.mean(gor)) if gor else 0.0)


def wsd(peak, n, warm=0.01, decay=0.2, final=0.1):
    w, d0 = max(1, int(n * warm)), int(n * (1 - decay))

    def f(t):
        if t <= w:
            return peak * t / w
        if t <= d0:
            return peak
        return peak * (1 - (1 - final) * (t - d0) / max(1, n - d0))
    return f


# ---------------------------------------------------------------- ölçüm
@torch.no_grad()
def bpb(m, x_eval, B=32):
    m.eval()
    tot, n = 0.0, 0
    per = []
    for i in range(0, len(x_eval), B):
        xb = x_eval[i:i + B]
        with torch.autocast("cpu", dtype=torch.bfloat16):
            lo = m(xb[:, :-1])["logits"]
        l = F.cross_entropy(lo.float().reshape(-1, lo.size(-1)), xb[:, 1:].reshape(-1), reduction="none").view(xb.size(0), -1)
        per.append(l.mean(1))
    m.train()
    per = torch.cat(per)
    return float(per.mean() / LN2), (per / LN2).numpy()


def router_durum(m):
    yuk = []
    for b in m.blocks:
        if b.is_moe:
            yuk.append(b.ffn.load.clone())
    return yuk


def yuk_ozet(toplam_yuk, E):
    o = []
    for l in toplam_yuk:
        f = (l / l.sum().clamp_min(1)).numpy()
        o.append({"olu": int((f < 0.1 / E).sum()), "max_ort": float(f.max() * E)})
    return {"olu_uzman": sum(x["olu"] for x in o), "max_ort_en_kotu": max(x["max_ort"] for x in o)}


def egit(m, rejim, a_e, x_eval, adim, lr, B, T, tohum, log_her, eval_her, bias_rate, etiket, olc_her=25):
    g = torch.Generator().manual_seed(tohum)
    torch.manual_seed(tohum)
    gr = grup_ayir(m)
    params = []
    for n, p, tur, uzman, router in gr:
        e = egitilir_mi(rejim, n, uzman, router)
        p.requires_grad_(e)
        if e:
            params.append((n, p, tur))
    opt = Opt(params, wsd(lr, adim), rejim, tohum=tohum)
    n_eg = sum(p.numel() for _, p, _ in params)
    n_top = sum(p.numel() for _, p, *_ in gr)
    kayit = {"rejim": rejim, "tohum": tohum, "egitilen_param": n_eg, "toplam_param": n_top, "adim": [], "eval": []}
    ema, sicrama, nan_say = None, 0, 0
    yuk_top = None
    t0 = time.time()
    v0, _ = bpb(m, x_eval)
    kayit["eval"].append([0, v0])
    print(f"[{etiket}] başlangıç bpb {v0:.4f} | eğitilen {n_eg/1e6:.2f}M / {n_top/1e6:.2f}M", flush=True)
    for s in range(1, adim + 1):
        x, y = parti(a_e, B, T, g)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = m(x, y)
        loss = out["loss"]
        for _, p, _ in params:
            p.grad = None
        loss.backward()
        # MaxText: gradyanlar grad_dtype'a (fp32) dökülür yalnız fp32 ağırlıkta; bf16 ağırlıkta bf16 kalır
        gn = torch.sqrt(sum((p.grad.float() ** 2).sum() for _, p, _ in params if p.grad is not None))
        if not torch.isfinite(gn):
            nan_say += 1
        olcek = min(1.0, 1.0 / (float(gn) + 1e-6))
        if olcek < 1.0:
            for _, p, _ in params:
                if p.grad is not None:
                    p.grad.mul_(olcek)
        opt.step(olc=(s % olc_her == 0))
        # yük biriktir (update_bias load'u sıfırlar; önce oku). Son %25'lik dilimdeki yük özetlenir.
        if s > 0.75 * adim:
            yl = router_durum(m)
            yuk_top = yl if yuk_top is None else [x + y_ for x, y_ in zip(yuk_top, yl)]
        if bias_rate > 0:
            m.update_router_bias()
        else:                                  # (b): denge bias'ı donuk
            for b in m.blocks:
                if b.is_moe:
                    b.ffn.load.zero_()
        lv = float(out["parts"]["L_LM"]) / LN2
        ema = lv if ema is None else ema + (lv - ema) / 200
        if s > 50 and lv > ema + 0.25:
            sicrama += 1
        if s % log_her == 0:
            kayit["adim"].append([s, lv, float(gn), opt.lr_fn(s)])
        if s % eval_her == 0 or s == adim:
            v, _ = bpb(m, x_eval)
            kayit["eval"].append([s, v])
            print(f"[{etiket}] adım {s} eğitim {lv:.4f} bpb | değer {v:.4f} | gn {float(gn):.3f} | "
                  f"{(time.time()-t0)/s:.2f} sn/adım", flush=True)
    kayit["sicrama"] = sicrama
    kayit["nan"] = nan_say
    kayit["yuvarlamada_kaybolan"] = float(np.mean(opt.kayip_oran)) if opt.kayip_oran else None
    kayit["yuvarlamada_kaybolan_son"] = float(np.mean(opt.kayip_oran[-5:])) if opt.kayip_oran else None
    kayit["goreli_adim"] = float(np.mean(opt.goreli)) if opt.goreli else None
    kayit["sure_dk"] = (time.time() - t0) / 60
    if yuk_top is not None:
        kayit["router"] = yuk_ozet(yuk_top, m.cfg.n_experts)
    for _, p, *_ in gr:
        p.requires_grad_(True)
    return kayit


def agirlik_rms(m):
    r = {}
    for n, p, tur, uzman, router in grup_ayir(m):
        if tur == "muon":
            k = "uzman" if uzman else ("router" if router else "diger")
            r.setdefault(k, []).append(float(p.detach().float().pow(2).mean().sqrt()))
    return {k: float(np.mean(v)) for k, v in r.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--d", type=int, default=256); ap.add_argument("--L", type=int, default=6)
    ap.add_argument("--E", type=int, default=32); ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--dexp", type=int, default=96)
    ap.add_argument("--T", type=int, default=256); ap.add_argument("--B", type=int, default=16)
    ap.add_argument("--adim0", type=int, default=1200); ap.add_argument("--lr0", type=float, default=2e-3)
    ap.add_argument("--adim1", type=int, default=800); ap.add_argument("--lr1", type=float, default=1e-4)
    ap.add_argument("--rejim", default="ref,a_yakin,a_sr,b")
    ap.add_argument("--tohumlar", default="0,1")
    ap.add_argument("--eval-n", type=int, default=256, help="değerlendirme penceresi sayısı (T+1 bayt)")
    ap.add_argument("--eval-her", type=int, default=100)
    ap.add_argument("--is-parcacigi", type=int, default=0, help="torch iş parçacığı (0 = tüm çekirdekler)")
    ap.add_argument("--yalniz-tohum", action="store_true", help="yalnız evre 0'ı koş ve tohumu kaydet")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(a.is_parcacigi or os.cpu_count() or 4)

    metin = metin_oku(a.jsonl)
    random.Random(0).shuffle(metin)
    n = len(metin)
    n_ev = max(50, int(0.06 * n))
    ev, kalan = metin[:n_ev], metin[n_ev:]
    k0 = int(0.6 * len(kalan))
    d0, d1 = kalan[:k0], kalan[k0:]
    a_ev = akis(ev)
    k = (len(a_ev) - 1) // (a.T + 1)
    x_eval = a_ev[:k * (a.T + 1)].view(k, a.T + 1)[: a.eval_n]
    a0, a1 = akis(d0), akis(d1)
    print(f"[veri] {n} belge | evre0 {len(a0)/1e6:.2f} MB | evre1 {len(a1)/1e6:.2f} MB | değer {len(x_eval)} pencere", flush=True)

    cfg = kucuk_cfg(a)
    tohum_pt = a.out / "tohum.pt"
    if tohum_pt.exists():
        m = JifrafLM(cfg); m.load_state_dict(torch.load(tohum_pt)); print("[evre0] tohum yüklendi", flush=True)
        ozet0 = json.loads((a.out / "evre0.json").read_text())
    else:
        torch.manual_seed(0)
        m = JifrafLM(cfg)
        print(f"[model] {sum(p.numel() for p in m.parameters())/1e6:.2f} M parametre; uzmanlar "
              f"{sum(p.numel() for n_, p in m.named_parameters() if '.experts.' in n_)/1e6:.2f} M", flush=True)
        ozet0 = egit(m, "ref", a0, x_eval, a.adim0, a.lr0, a.B, a.T, 0, 20, 200, cfg.bias_update_rate, "evre0")
        ozet0["agirlik_rms"] = agirlik_rms(m)
        torch.save(m.state_dict(), tohum_pt)
        (a.out / "evre0.json").write_text(json.dumps(ozet0, indent=1))
    if a.yalniz_tohum:
        return
    sd0 = {k_: v.clone() for k_, v in m.state_dict().items()}
    ek = f"{a.rejim.replace(',', '-')}_{a.tohumlar.replace(',', '-')}"

    sonuc = {"cfg": cfg.to_dict(), "evre0": {k_: ozet0[k_] for k_ in ("eval", "sicrama", "nan", "agirlik_rms") if k_ in ozet0},
             "evre1": [], "ayar": vars(a) | {"out": str(a.out), "jsonl": a.jsonl}}
    per_pencere = {}
    for rejim in a.rejim.split(","):
        for t in [int(x) for x in a.tohumlar.split(",")]:
            m = JifrafLM(cfg); m.load_state_dict(sd0)
            if rejim.startswith("a_"):
                m = m.to(torch.bfloat16)     # MaxText weight_dtype=bfloat16: ana fp32 kopya yok
                for b in m.blocks:           # tamponlar (denge bias'ı, yük) fp32 kalır
                    if b.is_moe:
                        b.ffn.expert_bias.data = b.ffn.expert_bias.data.float()
                        b.ffn.load.data = b.ffn.load.data.float()
                m.rope_cos.data, m.rope_sin.data = m.rope_cos.float(), m.rope_sin.float()
            r = egit(m, rejim, a1, x_eval, a.adim1, a.lr1, a.B, a.T, 100 + t, 10, a.eval_her,
                     cfg.bias_update_rate if rejim != "b" else 0.0, f"{rejim}/t{t}")
            r["agirlik_rms_son"] = agirlik_rms(m)
            _, per = bpb(m, x_eval)
            per_pencere[f"{rejim}/{t}"] = per.tolist()
            sonuc["evre1"].append(r)
            (a.out / f"sonuc_{ek}.json").write_text(json.dumps(sonuc, indent=1))
            (a.out / f"pencere_{ek}.json").write_text(json.dumps(per_pencere))
    print("[bitti]", flush=True)


if __name__ == "__main__":
    main()
