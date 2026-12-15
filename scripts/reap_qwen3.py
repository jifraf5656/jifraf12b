#!/usr/bin/env python3
"""Qwen3-MoE (varsayılan Qwen/Qwen3-30B-A3B) için Türkçe kalibrasyonlu REAP uzman budaması + Türkçe bpb ölçümü.

Eğitim YOK. Model katman katman işlenir: aynı anda yalnız bir katmanın ağırlıkları cihazdadır (bf16'da ~1,25 GB),
safetensors parçaları sırayla indirilip işi bitince silinebilir (disk tepe ~10 GB). Böylece 16 GB'lık tek GPU
(Kaggle T4/P100) ya da yalnız CPU yeter; 4 bit nicemleme gerekmez, ölçüm bf16 kesinliğindedir.

Akış (tek geçiş, her katman için):
  1) Kalibrasyon blokları TAM modelden (128 uzman) geçer; her uzman için REAP puanı biriktirilir:
         S_j = (1/|X_j|) * Σ_{x∈X_j} g_j(x) * ||f_j(x)||_2
     X_j: j'yi top-k'ya seçen tokenlar, g_j: normalize kapı ağırlığı (norm_topk_prob), f_j: uzman çıktısı.
     (Lasby vd. 2025, "REAP: Router-weighted Expert Activation Pruning", tek atımlık, katman başına.)
  2) Her hedef K için (64/48/24) katmandaki en yüksek puanlı K uzman tutulur.
  3) Değerlendirme pencereleri her yapılandırma için (128 ve her K) ayrı ayrı o katmandan geçer. Budanmış uzmanların
     router logit'i -inf yapılır: softmax + top-k + yeniden normalize, uzmanları fiziksel olarak silmekle
     matematiksel olarak aynıdır (betik --kaydet ile fiziksel budanmış checkpoint de yazabilir, doğrulama testi
     ikisinin aynı logit'i verdiğini gösterir).
  Kalibrasyon durumları hep budanmamış modelden ilerler (REAP'teki gibi tek atım).

Ölçü, depodaki eq0.kayan_olc ile aynıdır: her belge [<|endoftext|>] + belge tokenları olarak akışa eklenir, ayraç
tahminleri sayılmaz; kayan pencere 1024, adım 512 (ilk pencere hariç yalnız ikinci yarı sayılır);
bpb = belge nll toplamı / ln2 / belgelerin UTF-8 bayt toplamı.

Kalibrasyon metni değerlendirme metninden ayrı tutulur: değerlendirme belgeleriyle herhangi bir 8 kelimelik dizisi
(Türkçe küçük harf, yalnız \\w+ kelimeleri; depodaki sızıntı filtresiyle aynı N) ortak olan kalibrasyon belgesi atılır.

Örnek:
  python reap_qwen3.py --eval .../faz1mini/val_bagimsiz/ham/tr.jsonl --out sonuc/
  python reap_qwen3.py --eval tr.jsonl --kalib kalib_tr.jsonl --out sonuc/ --sil-parca   # yerel kalibrasyon dosyası
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

LN2 = math.log(2)


def log(*a):
    print(f"[reap {time.strftime('%H:%M:%S')}]", *a, flush=True)


# ------------------------------------------------------------------ metin ve sızıntı
_WORD = re.compile(r"\w+", re.UNICODE)


def tr_lower(s: str) -> str:
    return s.replace("I", "ı").replace("İ", "i").lower()


def ngram_kumesi(text: str, n: int = 8) -> set[bytes]:
    ws = _WORD.findall(tr_lower(text))
    return {hashlib.blake2b(" ".join(ws[i:i + n]).encode(), digest_size=8).digest() for i in range(len(ws) - n + 1)}


def jsonl_oku(p: Path, alan: str, n: int | None) -> list[dict]:
    out = []
    with p.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                if alan != "text":
                    d["text"] = d[alan]
                out.append(d)
                if n and len(out) >= n:
                    break
    return out


def kalib_kaynagi(a):
    if a.kalib:
        p = Path(a.kalib)
        if p.suffix == ".jsonl":
            with p.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        yield json.loads(line)[a.kalib_alan]
        else:
            yield from p.read_text(encoding="utf-8").split("\n\n")
        return
    from datasets import load_dataset
    ds = load_dataset(a.kalib_hf, a.kalib_hf_config, split="train", streaming=True)
    ds = ds.shuffle(seed=a.tohum, buffer_size=10_000)
    for r in ds:
        yield r[a.kalib_alan]


def kalib_metinleri(a, eval_ng: set[bytes], tok, sep: int) -> tuple[list[list[int]], dict]:
    """Değerlendirmeyle 8-gram paylaşmayan belgelerden a.kalib_blok x a.kalib_uzunluk tokenlık paket bloklar."""
    gerek = a.kalib_blok * a.kalib_uzunluk
    akis, alinan, atilan_sizinti, atilan_kisa, bayt = [], 0, 0, 0, 0
    for t in kalib_kaynagi(a):
        if not t or len(t) < a.kalib_min_karakter:
            atilan_kisa += 1
            continue
        if ngram_kumesi(t) & eval_ng:
            atilan_sizinti += 1
            continue
        ids = tok(t, add_special_tokens=False)["input_ids"][: a.kalib_belge_max_token]
        akis.append(sep)
        akis.extend(ids)
        alinan += 1
        bayt += len(t.encode("utf-8"))
        if len(akis) >= gerek:
            break
    if len(akis) < a.kalib_uzunluk:
        raise SystemExit("kalibrasyon metni yetersiz")
    nb = min(a.kalib_blok, len(akis) // a.kalib_uzunluk)
    bloklar = [akis[i * a.kalib_uzunluk:(i + 1) * a.kalib_uzunluk] for i in range(nb)]
    bilgi = {"kaynak": a.kalib or f"{a.kalib_hf}:{a.kalib_hf_config}", "belge": alinan, "bayt": bayt,
             "blok": nb, "blok_uzunluk": a.kalib_uzunluk, "token": nb * a.kalib_uzunluk,
             "sizinti_nedeniyle_atilan": atilan_sizinti, "kisa_atilan": atilan_kisa}
    return bloklar, bilgi


def eval_pencereleri(docs_ids: list[list[int]], sep: int, pencere: int, adim: int):
    """eq0.kayan_olc ile birebir aynı pencere düzeni."""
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


# ------------------------------------------------------------------ ağırlıklar (parça parça)
class Agirliklar:
    """safetensors parçalarını gerektikçe getirir; --sil-parca ile artık gerekmeyen parçayı siler."""

    def __init__(self, a, dizin: Path):
        self.repo, self.dizin, self.sil = a.model, dizin, a.sil_parca
        self.yerel = a.yerel is not None
        idx = dizin / "model.safetensors.index.json"
        if not idx.exists() and not (dizin / "model.safetensors").exists():
            self._indir("model.safetensors.index.json")
        if idx.exists():
            self.harita = json.loads(idx.read_text())["weight_map"]
        else:
            from safetensors import safe_open
            with safe_open(str(dizin / "model.safetensors"), "pt") as f:
                self.harita = {k: "model.safetensors" for k in f.keys()}
        self.acik: dict[str, object] = {}

    def _indir(self, ad: str):
        if self.yerel:
            raise FileNotFoundError(self.dizin / ad)
        from huggingface_hub import hf_hub_download
        t0 = time.time()
        hf_hub_download(self.repo, ad, local_dir=str(self.dizin))
        log(f"indirildi {ad} ({time.time() - t0:.0f} sn)")

    def _ac(self, parca: str):
        if parca not in self.acik:
            if not (self.dizin / parca).exists():
                self._indir(parca)
            from safetensors import safe_open
            self.acik[parca] = safe_open(str(self.dizin / parca), "pt")
        return self.acik[parca]

    def var(self, ad: str) -> bool:
        return ad in self.harita

    def al(self, ad: str) -> torch.Tensor:
        return self._ac(self.harita[ad]).get_tensor(ad)

    def birak(self, kalan: set[str]):
        gerekli = {self.harita[k] for k in kalan if k in self.harita}
        for p in list(self.acik):
            if p not in gerekli:
                del self.acik[p]
                if self.sil and not self.yerel:
                    try:
                        os.remove(self.dizin / p)
                        log(f"silindi {p}")
                    except OSError:
                        pass


# ------------------------------------------------------------------ model parçaları
def rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    dt = x.dtype
    h = x.float()
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    return w * h.to(dt)


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


class Cfg:
    def __init__(self, hc: dict):
        self.L = hc["num_hidden_layers"]
        self.d = hc["hidden_size"]
        self.hq = hc["num_attention_heads"]
        self.hkv = hc["num_key_value_heads"]
        self.hd = hc.get("head_dim") or self.d // self.hq
        self.E = hc.get("num_experts") or hc.get("num_local_experts") or 0
        self.k = hc["num_experts_per_tok"]
        self.norm_topk = hc.get("norm_topk_prob", True)
        self.eps = hc.get("rms_norm_eps", 1e-6)
        rp = hc.get("rope_parameters") or hc.get("rope_scaling") or {}
        self.theta = float(hc.get("rope_theta") or rp.get("rope_theta") or 1e6)
        assert rp.get("rope_type", "default") in ("default", None), f"rope ölçekleme desteklenmiyor: {rp}"
        assert not hc.get("attention_bias", False), "dikkat bias'ı desteklenmiyor"
        self.mlp_only = set(hc.get("mlp_only_layers") or [])
        self.sparse_step = hc.get("decoder_sparse_step", 1)
        self.tie = hc.get("tie_word_embeddings", False)
        self.act = hc.get("hidden_act", "silu")
        assert self.act == "silu", self.act

    def moe_mu(self, i: int) -> bool:
        return i not in self.mlp_only and self.E > 0 and (i + 1) % self.sparse_step == 0


def katman_yukle(W: Agirliklar, c: Cfg, i: int, dev, dt) -> dict:
    p = f"model.layers.{i}."
    g = lambda n: W.al(p + n).to(dev, dt)  # noqa: E731
    k = {"ln1": g("input_layernorm.weight"), "ln2": g("post_attention_layernorm.weight"),
         "q": g("self_attn.q_proj.weight"), "k": g("self_attn.k_proj.weight"), "v": g("self_attn.v_proj.weight"),
         "o": g("self_attn.o_proj.weight"), "qn": g("self_attn.q_norm.weight"), "kn": g("self_attn.k_norm.weight")}
    if not c.moe_mu(i):
        k["mlp"] = (g("mlp.gate_proj.weight"), g("mlp.up_proj.weight"), g("mlp.down_proj.weight"))
        return k
    k["router"] = g("mlp.gate.weight")
    if W.var(p + "mlp.experts.gate_up_proj"):            # transformers v5 birleşik düzen
        gu, dn = g("mlp.experts.gate_up_proj"), g("mlp.experts.down_proj")
        I = gu.shape[1] // 2
        k["uz"] = [(gu[e, :I], gu[e, I:], dn[e]) for e in range(c.E)]
    else:                                                 # hub düzeni (uzman başına)
        k["uz"] = [(g(f"mlp.experts.{e}.gate_proj.weight"), g(f"mlp.experts.{e}.up_proj.weight"),
                    g(f"mlp.experts.{e}.down_proj.weight")) for e in range(c.E)]
    return k


def katman_isimleri(W: Agirliklar, i: int) -> set[str]:
    p = f"model.layers.{i}."
    return {n for n in W.harita if n.startswith(p)}


def rope(c: Cfg, T: int, dev, dt):
    inv = 1.0 / (c.theta ** (torch.arange(0, c.hd, 2, dtype=torch.int64).to(dev, torch.float) / c.hd))
    f = torch.arange(T, device=dev, dtype=torch.float)[:, None] * inv[None, :]
    emb = torch.cat((f, f), dim=-1)
    return emb.cos().to(dt), emb.sin().to(dt)


def dikkat(x, k, c: Cfg, cs):
    B, T, _ = x.shape
    h = rmsnorm(x, k["ln1"], c.eps)
    q = rmsnorm(F.linear(h, k["q"]).view(B, T, c.hq, c.hd), k["qn"], c.eps).transpose(1, 2)
    kk = rmsnorm(F.linear(h, k["k"]).view(B, T, c.hkv, c.hd), k["kn"], c.eps).transpose(1, 2)
    v = F.linear(h, k["v"]).view(B, T, c.hkv, c.hd).transpose(1, 2)
    cos, sin = cs[0][:T], cs[1][:T]
    q = q * cos + rotate_half(q) * sin
    kk = kk * cos + rotate_half(kk) * sin
    r = c.hq // c.hkv
    kk = kk.repeat_interleave(r, dim=1)
    v = v.repeat_interleave(r, dim=1)
    o = F.scaled_dot_product_attention(q, kk, v, is_causal=True, scale=c.hd ** -0.5)
    return x + F.linear(o.transpose(1, 2).reshape(B, T, c.hq * c.hd), k["o"])


def moe(x2, k, c: Cfg, maske: torch.Tensor | None, sal: dict | None, gecerli: torch.Tensor | None):
    """x2: [N, d]. maske: [E] bool (True = tutulan uzman). sal: REAP biriktiricileri (yalnız kalibrasyonda)."""
    lg = F.linear(x2, k["router"])
    if maske is not None:
        lg = lg.masked_fill(~maske, float("-inf"))
    pr = torch.softmax(lg, dim=-1, dtype=torch.float)
    w, idx = torch.topk(pr, c.k, dim=-1)
    if c.norm_topk:
        w = w / w.sum(-1, keepdim=True)
    w = w.to(lg.dtype)
    out = torch.zeros_like(x2)
    for e in idx.unique().tolist():
        tok, slot = torch.where(idx == e)
        gp, up, dp = k["uz"][e]
        xe = x2[tok]
        y = F.linear(F.silu(F.linear(xe, gp)) * F.linear(xe, up), dp)
        we = w[tok, slot]
        if sal is not None:
            m = gecerli[tok] if gecerli is not None else torch.ones_like(tok, dtype=torch.bool)
            gn = we.float()[m]
            nr = y.float()[m].norm(dim=-1)
            sal["gn"][e] += float((gn * nr).sum())
            sal["g"][e] += float(gn.sum())
            sal["n"][e] += float(nr.sum())
            sal["say"][e] += int(m.sum())
        out.index_add_(0, tok, (y * we[:, None]).to(out.dtype))
    return out


def katman_ileri(x, k, c: Cfg, cs, maske=None, sal=None, gecerli=None):
    x = dikkat(x, k, c, cs)
    h = rmsnorm(x, k["ln2"], c.eps)
    B, T, d = h.shape
    if "mlp" in k:
        gp, up, dp = k["mlp"]
        y = F.linear(F.silu(F.linear(h, gp)) * F.linear(h, up), dp)
    else:
        y = moe(h.reshape(-1, d), k, c, maske, sal, None if gecerli is None else gecerli.reshape(-1)).view(B, T, d)
    return x + y


# ------------------------------------------------------------------ fiziksel budanmış checkpoint
def kaydet_katman(W: Agirliklar, c: Cfg, i: int, tut: list[int], hedef: Path):
    from safetensors.torch import save_file
    p = f"model.layers.{i}."
    sd = {}
    for n in katman_isimleri(W, i):
        if ".mlp.experts." in n or n == p + "mlp.gate.weight":
            continue
        sd[n] = W.al(n).contiguous()
    if c.moe_mu(i):
        sd[p + "mlp.gate.weight"] = W.al(p + "mlp.gate.weight")[tut].contiguous()
        if W.var(p + "mlp.experts.gate_up_proj"):
            gu, dn = W.al(p + "mlp.experts.gate_up_proj"), W.al(p + "mlp.experts.down_proj")
            I = gu.shape[1] // 2
            for yeni, e in enumerate(tut):
                sd[p + f"mlp.experts.{yeni}.gate_proj.weight"] = gu[e, :I].contiguous()
                sd[p + f"mlp.experts.{yeni}.up_proj.weight"] = gu[e, I:].contiguous()
                sd[p + f"mlp.experts.{yeni}.down_proj.weight"] = dn[e].contiguous()
        else:
            for yeni, e in enumerate(tut):
                for pr in ("gate_proj", "up_proj", "down_proj"):
                    sd[p + f"mlp.experts.{yeni}.{pr}.weight"] = W.al(p + f"mlp.experts.{e}.{pr}.weight")
    ad = f"model-katman-{i:03d}.safetensors"
    save_file(sd, str(hedef / ad), metadata={"format": "pt"})
    return {n: ad for n in sd}


# ------------------------------------------------------------------ ana akış
def calistir(a) -> dict:
    t0 = time.time()
    torch.manual_seed(a.tohum)
    dev = torch.device(a.cihaz or ("cuda" if torch.cuda.is_available() else "cpu"))
    if a.dtype == "auto":
        dt = torch.bfloat16 if (dev.type == "cpu" or torch.cuda.get_device_capability(dev)[0] >= 8) else torch.float32  # T4/P100: fp32
    else:
        dt = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[a.dtype]
    if dev.type == "cpu":
        torch.set_num_threads(os.cpu_count() or 4)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    # model dosyaları (önce yalnız küçük dosyalar)
    mdir = Path(a.yerel) if a.yerel else Path(a.indirme_dizini)
    if not a.yerel:
        from huggingface_hub import snapshot_download
        snapshot_download(a.model, local_dir=str(mdir), allow_patterns=["*.json", "*.txt", "merges.txt", "vocab.json",
                                                                         "tokenizer*"])
    hc = json.loads((mdir / "config.json").read_text())
    c = Cfg(hc)
    hedefler = sorted({int(x) for x in a.uzman.split(",") if int(x) < c.E}, reverse=True)
    for K in hedefler:
        assert K >= c.k, f"K={K} < top-k={c.k}"
    yapilar = [c.E] + hedefler
    log(f"model {a.model} | {c.L} katman, {c.E} uzman, top-{c.k} | cihaz {dev} {dt} | yapılar {yapilar}")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(mdir))
    sep = tok.convert_tokens_to_ids("<|endoftext|>")

    # değerlendirme
    docs = jsonl_oku(Path(a.eval), a.eval_alan, a.eval_belge)
    metin = [d["text"] for d in docs]
    ids = [tok(t, add_special_tokens=False)["input_ids"] for t in metin]
    bayt = np.array([len(t.encode("utf-8")) for t in metin], dtype=np.int64)
    akis, belge, pen = eval_pencereleri(ids, sep, a.pencere, a.adim)
    eval_bilgi = {"dosya": a.eval, "belge": len(docs), "bayt": int(bayt.sum()), "token": int(sum(map(len, ids))),
                  "pencere": len(pen), "pencere_boyu": a.pencere, "adim": a.adim}
    log("değerlendirme", eval_bilgi)

    # kalibrasyon (değerlendirmeyle örtüşmeyen)
    eval_ng = set()
    for t in metin:
        eval_ng |= ngram_kumesi(t)
    kbloklar, kalib_bilgi = kalib_metinleri(a, eval_ng, tok, sep)
    log("kalibrasyon", kalib_bilgi)
    del eval_ng

    W = Agirliklar(a, mdir)
    sdt = dt  # durumlar (artık akış) CPU'da hesap tipinde tutulur
    Tp = a.pencere
    xin = np.zeros((len(pen), Tp), dtype=np.int64)
    gec = np.zeros((len(pen), Tp), dtype=bool)        # sayılan çıktı konumları (hedefi bir belge tokenı)
    for r, (s, e, sb) in enumerate(pen):
        xin[r, :e - s] = akis[s:e]
        pos = np.arange(s + sb, e)
        gec[r, sb:e - s] = belge[pos + 1] >= 0
    kin = torch.tensor(kbloklar, dtype=torch.long)

    emb = W.al("model.embed_tokens.weight")
    hk = emb[kin].to(sdt)
    he0 = emb[torch.from_numpy(xin)].to(sdt)
    he = {K: he0.clone() for K in yapilar}
    del he0
    lm_ad = "model.embed_tokens.weight" if c.tie or not W.var("lm_head.weight") else "lm_head.weight"
    if lm_ad != "model.embed_tokens.weight":
        del emb
    gb = lambda t: t.numel() * t.element_size() / 2**30  # noqa: E731
    log(f"bellek: kalibrasyon durumları {gb(hk):.2f} GB, değerlendirme {len(yapilar)} x {gb(he[c.E]):.2f} GB")
    son_isimler = {"model.norm.weight", lm_ad}
    W.birak(set().union(*[katman_isimleri(W, j) for j in range(c.L)], son_isimler))

    cs = rope(c, max(Tp, a.kalib_uzunluk), dev, dt)
    kaydet_dir, kaydet_harita = None, {}
    if a.kaydet:
        kaydet_dir = out / f"budanmis_{a.kaydet}"
        kaydet_dir.mkdir(parents=True, exist_ok=True)
    puanlar = {}
    for i in range(c.L):
        ti = time.time()
        k = katman_yukle(W, c, i, dev, dt)
        sal = None
        if c.moe_mu(i):
            sal = {n: np.zeros(c.E, dtype=np.float64) for n in ("gn", "g", "n", "say")}
        for b0 in range(0, len(hk), a.batch_kalib):
            x = hk[b0:b0 + a.batch_kalib].to(dev)
            hk[b0:b0 + a.batch_kalib] = katman_ileri(x, k, c, cs, None, sal).to("cpu", sdt)
        maskeler = {c.E: None}
        if sal is not None:
            S = np.where(sal["say"] > 0, sal["gn"] / np.maximum(sal["say"], 1), 0.0)
            sira = np.lexsort((-sal["say"], -S))            # REAP puanına göre azalan; eşitlikte sık kullanılan önce
            tut_k = {}
            for K in hedefler:
                tut = sorted(sira[:K].tolist())
                m = torch.zeros(c.E, dtype=torch.bool, device=dev)
                m[tut] = True
                maskeler[K] = m
                tut_k[K] = tut
            toplam = max(sal["say"].sum(), 1)
            puanlar[i] = {"reap": S.round(6).tolist(), "frekans": (sal["say"] / toplam).round(6).tolist(),
                          "ort_kapi": (sal["g"] / np.maximum(sal["say"], 1)).round(6).tolist(),
                          "ort_norm": (sal["n"] / np.maximum(sal["say"], 1)).round(6).tolist(),
                          "tutulan": {str(K): v for K, v in tut_k.items()},
                          "hic_secilmeyen": int((sal["say"] == 0).sum())}
        for K in yapilar:
            m = maskeler.get(K)
            for b0 in range(0, len(he[K]), a.batch_eval):
                x = he[K][b0:b0 + a.batch_eval].to(dev)
                he[K][b0:b0 + a.batch_eval] = katman_ileri(x, k, c, cs, m).to("cpu", sdt)
        if kaydet_dir is not None:
            tut = puanlar[i]["tutulan"][str(a.kaydet)] if c.moe_mu(i) else []
            kaydet_harita.update(kaydet_katman(W, c, i, tut, kaydet_dir))
        del k
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        W.birak(set().union(*[katman_isimleri(W, j) for j in range(i + 1, c.L)], son_isimler))
        if puanlar.get(i):
            p = puanlar[i]
            ek = f" | hiç seçilmeyen uzman {p['hic_secilmeyen']}"
        else:
            ek = ""
        log(f"katman {i + 1}/{c.L} ({time.time() - ti:.0f} sn, toplam {(time.time() - t0) / 60:.1f} dk){ek}")
        (out / "reap_puanlari.json").write_text(json.dumps(puanlar))

    # son norm + lm_head + nll
    nw = W.al("model.norm.weight").to(dev, dt)
    lm = (emb if lm_ad == "model.embed_tokens.weight" else W.al(lm_ad)).to(dev, dt)
    hed = np.zeros((len(pen), Tp), dtype=np.int64)
    bel = np.full((len(pen), Tp), -1, dtype=np.int64)
    for r, (s, e, sb) in enumerate(pen):
        pos = np.arange(s + sb, e)
        hed[r, sb:e - s] = akis[pos + 1]
        bel[r, sb:e - s] = belge[pos + 1]
    sonuc = {}
    for K in yapilar:
        nll = np.zeros(len(docs))
        for r in range(len(pen)):
            ok = torch.from_numpy(gec[r])
            if not ok.any():
                continue
            h = rmsnorm(he[K][r][ok].to(dev), nw, c.eps)
            hd = torch.from_numpy(hed[r][gec[r]]).to(dev)
            l = torch.cat([F.cross_entropy(F.linear(h[j:j + 256], lm).float(), hd[j:j + 256], reduction="none")
                           for j in range(0, len(h), 256)]).cpu().numpy()
            np.add.at(nll, bel[r][gec[r]], l)
        bpb = float(nll.sum() / LN2 / bayt.sum())
        s = {"bpb": round(bpb, 5)}
        if all("kaynak" in d for d in docs):
            s["kaynak"] = {kk: round(float(nll[[d["kaynak"] == kk for d in docs]].sum() / LN2 /
                                           bayt[[d["kaynak"] == kk for d in docs]].sum()), 4)
                           for kk in sorted({d["kaynak"] for d in docs})}
        sonuc[K] = s
        np.savez(out / f"belge_nll_{K}.npz", nll=nll, bayt=bayt)
        log(f"{K} uzman: TR bpb {bpb:.4f}")
    for K in yapilar:
        sonuc[K]["fark"] = round(sonuc[K]["bpb"] - sonuc[c.E]["bpb"], 5)
        sonuc[K]["fark_yuzde"] = round(100 * sonuc[K]["fark"] / sonuc[c.E]["bpb"], 2)

    if kaydet_dir is not None:
        from safetensors.torch import save_file
        diger = {"model.norm.weight": W.al("model.norm.weight"), "model.embed_tokens.weight":
                 (emb if lm_ad == "model.embed_tokens.weight" else W.al("model.embed_tokens.weight"))}
        if lm_ad != "model.embed_tokens.weight":
            diger[lm_ad] = W.al(lm_ad)
        save_file({n: t.contiguous() for n, t in diger.items()}, str(kaydet_dir / "model-diger.safetensors"),
                  metadata={"format": "pt"})
        kaydet_harita.update({n: "model-diger.safetensors" for n in diger})
        (kaydet_dir / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": kaydet_harita}))
        yhc = dict(hc)
        yhc["num_local_experts" if "num_local_experts" in hc else "num_experts"] = a.kaydet
        (kaydet_dir / "config.json").write_text(json.dumps(yhc, indent=2))
        for f in mdir.iterdir():
            if f.name.startswith("tokenizer") or f.name in ("vocab.json", "merges.txt", "generation_config.json"):
                shutil.copy(f, kaydet_dir / f.name)
        log(f"budanmış checkpoint: {kaydet_dir}")

    ozet = {"model": a.model, "yontem": "REAP: S_j = ort_{x∈X_j} g_j(x)·||f_j(x)||2, katman başına en yüksek K",
            "olcu": "eq0.kayan_olc ile aynı: <|endoftext|> ayraç, pencere/adım, nll/ln2/UTF-8 bayt",
            "cihaz": str(dev), "dtype": str(dt), "kalibrasyon": kalib_bilgi, "degerlendirme": eval_bilgi,
            "sonuc": {str(K): v for K, v in sonuc.items()}, "sure_dk": round((time.time() - t0) / 60, 1)}
    (out / "ozet.json").write_text(json.dumps(ozet, indent=1, ensure_ascii=False))
    satir = ["| Uzman/katman | TR bpb | Fark | Fark % |", "|---|---|---|---|"]
    for K in yapilar:
        s = sonuc[K]
        satir.append(f"| {K} | {s['bpb']:.4f} | {s['fark']:+.4f} | {s['fark_yuzde']:+.2f} |")
    tablo = "\n".join(satir)
    (out / "tablo.md").write_text(tablo + "\n")
    print(tablo, flush=True)
    return ozet


def arg_ayristir(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen3-30B-A3B", help="HF depo adı (ör. Qwen/Qwen3-30B-A3B-Base)")
    p.add_argument("--yerel", default=None, help="model zaten diskteyse dizini (indirme/silme yapılmaz)")
    p.add_argument("--indirme-dizini", default="/tmp/qwen3_moe")
    p.add_argument("--sil-parca", action="store_true", help="işi biten safetensors parçasını sil (disk tepe ~10 GB)")
    p.add_argument("--eval", required=True, help="faz1mini/val_bagimsiz/ham/tr.jsonl")
    p.add_argument("--eval-alan", default="text")
    p.add_argument("--eval-belge", type=int, default=None, help="ilk N belge (varsayılan: hepsi)")
    p.add_argument("--pencere", type=int, default=1024)
    p.add_argument("--adim", type=int, default=512)
    p.add_argument("--kalib", default=None, help="yerel kalibrasyon .jsonl (alan --kalib-alan) ya da düz metin")
    p.add_argument("--kalib-alan", default="text")
    p.add_argument("--kalib-hf", default="epfml/FineWeb2-HQ")
    p.add_argument("--kalib-hf-config", default="tur_Latn")
    p.add_argument("--kalib-blok", type=int, default=256)
    p.add_argument("--kalib-uzunluk", type=int, default=2048)
    p.add_argument("--kalib-belge-max-token", type=int, default=4096)
    p.add_argument("--kalib-min-karakter", type=int, default=500)
    p.add_argument("--uzman", default="64,48,24", help="hedef uzman sayıları (katman başına)")
    p.add_argument("--kaydet", type=int, default=None, help="bu K için fiziksel budanmış checkpoint yaz (ör. 48)")
    p.add_argument("--cihaz", default=None)
    p.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    p.add_argument("--batch-kalib", type=int, default=4)
    p.add_argument("--batch-eval", type=int, default=8)
    p.add_argument("--tohum", type=int, default=1234)
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


if __name__ == "__main__":
    calistir(arg_ayristir())
