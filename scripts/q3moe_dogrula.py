"""jif2gguf.py --hf (qwen3moe, Q3_H128) çıktısını küçültülmüş, REAP ile 48/128 budanmış bir Qwen3-MoE'de doğrular.

Gerçek Qwen3-30B-A3B ağırlıkları bu ortamdan indirilemediği için (Hugging Face ve Kaggle kapalı) aynı mimaride küçük bir
model kurulur ve gerçek hattan geçirilir:
  1) Qwen3-MoE (128 uzman, top-8, norm_topk_prob, q/k RMSNorm, GQA, kafa boyu 128, gerçek Qwen sözlüğü 151936) Türkçe
     metinde kısa eğitilir (yük dengesi kaybıyla), bf16 HF dizini olarak kaydedilir.
  2) Kendi PyTorch başvurumuz transformers Qwen3MoeForCausalLM ile karşılaştırılır (mimari yorumu doğru mu).
  3) reap_qwen3.py (depodaki betik, değiştirilmeden) REAP puanlarını çıkarır, 48 uzmana budar (--kaydet 48), 128/48 bpb.
  4) jif2gguf.py --hf: (a) budanmış checkpoint'ten, (b) budanmamış checkpoint + --reap ile; ikisi bit bit aynı olmalı.
  5) llama.cpp'nin kendi convert_hf_to_gguf.py'si (f32) ile karşılaştırma: sözlük/üst veri aynı mı, f32 GGUF logitleri
     PyTorch ile aynı mı (qwen3moe grafiği + 48 uzman + softmax yönlendirme).
  6) Q3_H128 GGUF logitleri = PyTorch W3A8_H başvurusu (aynı RTN kodları, fp16 ölçek, etkinlikte Hadamard + int8);
     gömme/lm_head f32 (kesin eşdeğerlik) ve dağıtım türleri (varsayılan q4_k / q6_k). Gürültü tabanı ve tek tek üretim
     yolu da ölçülür.
  7) Sözlük: llama.cpp tokenizasyonu = HF tokenizers (Türkçe değerlendirme metinleri).

Kullanım:
  python scripts/q3moe_dogrula.py --llama-cpp ~/llama.cpp --harness ~/llama.cpp/build/bin/jif_logits \\
      --sozluk TOKENIZER_DIZINI --jsonl metin1.jsonl ... --out OUT
  TOKENIZER_DIZINI: gerçek Qwen3 tokenizer.json'u; yoksa scripts/qwen3_sozluk_kur.py ile çevrimdışı kurulur.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

B_ = Path(__file__).resolve().parent
sys.path.insert(0, str(B_))
import jif2gguf as jg  # noqa: E402


def log(*a):
    print(f"[q3moe {time.strftime('%H:%M:%S')}]", *a, flush=True)


# ------------------------------------------------------------------------------------------------ veri
def metinler(yollar: list[str]) -> list[str]:
    """jsonl kayıtlarındaki tüm metin alanları (iç içe dahil) -> kayıt başına bir belge."""
    def topla(v, out):
        if isinstance(v, str):
            if len(v) > 20 and not v.isascii() or len(v) > 60:
                out.append(v)
        elif isinstance(v, dict):
            for x in v.values():
                topla(x, out)
        elif isinstance(v, list):
            for x in v:
                topla(x, out)
    gor, out = set(), []
    for y in yollar:
        for line in open(y, encoding="utf-8"):
            if not line.strip():
                continue
            p: list[str] = []
            topla(json.loads(line), p)
            t = "\n".join(dict.fromkeys(p))
            if len(t) >= 200 and t not in gor:
                gor.add(t); out.append(t)
    return out


# ------------------------------------------------------------------------------------------------ model
class Cfg:
    def __init__(self, hc):
        self.L, self.D = hc["num_hidden_layers"], hc["hidden_size"]
        self.hq, self.hkv, self.hd = hc["num_attention_heads"], hc["num_key_value_heads"], hc["head_dim"]
        self.E, self.k, self.ff = hc["num_experts"], hc["num_experts_per_tok"], hc["moe_intermediate_size"]
        self.V, self.eps, self.theta = hc["vocab_size"], hc["rms_norm_eps"], hc["rope_theta"]


def rms(x, w, eps):
    h = x.float()
    return w * (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps))


def rot(x):
    a, b = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-b, a), -1)


def ileri(W: dict, x: torch.Tensor, c: Cfg, lin=None, aux: list | None = None, son_lin=None) -> torch.Tensor:
    """HF adlı ağırlık sözlüğüyle Qwen3-MoE ileri geçişi (reap_qwen3.py ile aynı matematik).
    lin(ad, h, W) -> doğrusal katman (varsayılan F.linear); nicemli başvuru için değiştirilir."""
    lin = lin or (lambda ad, h, w: F.linear(h, w))
    B, T = x.shape
    h = W["model.embed_tokens.weight"][x]
    inv = 1.0 / (c.theta ** (torch.arange(0, c.hd, 2).float() / c.hd))
    f = torch.arange(T).float()[:, None] * inv[None]
    emb = torch.cat((f, f), -1)
    cos, sin = emb.cos(), emb.sin()
    for i in range(c.L):
        p = f"model.layers.{i}."
        a = rms(h, W[p + "input_layernorm.weight"], c.eps)
        q = lin(p + "self_attn.q_proj", a, W[p + "self_attn.q_proj.weight"]).view(B, T, c.hq, c.hd)
        k = lin(p + "self_attn.k_proj", a, W[p + "self_attn.k_proj.weight"]).view(B, T, c.hkv, c.hd)
        v = lin(p + "self_attn.v_proj", a, W[p + "self_attn.v_proj.weight"]).view(B, T, c.hkv, c.hd)
        q = rms(q, W[p + "self_attn.q_norm.weight"], c.eps).transpose(1, 2)
        k = rms(k, W[p + "self_attn.k_norm.weight"], c.eps).transpose(1, 2)
        v = v.transpose(1, 2)
        q, k = q * cos + rot(q) * sin, k * cos + rot(k) * sin
        r = c.hq // c.hkv
        o = F.scaled_dot_product_attention(q, k.repeat_interleave(r, 1), v.repeat_interleave(r, 1), is_causal=True,
                                           scale=c.hd ** -0.5)
        h = h + lin(p + "self_attn.o_proj", o.transpose(1, 2).reshape(B, T, -1), W[p + "self_attn.o_proj.weight"])
        a = rms(h, W[p + "post_attention_layernorm.weight"], c.eps).reshape(B * T, -1)
        lg = F.linear(a, W[p + "mlp.gate.weight"])
        pr = torch.softmax(lg, -1, dtype=torch.float)
        E = pr.shape[-1]
        wk, idx = torch.topk(pr, c.k, -1)
        wk = wk / wk.sum(-1, keepdim=True)
        if aux is not None:                                   # Switch yük dengesi: E * Σ f_e P_e
            fe = torch.zeros(E).index_add_(0, idx.reshape(-1), torch.ones(idx.numel())) / idx.numel()
            aux.append(E * (fe * pr.mean(0)).sum())
        out = torch.zeros_like(a)
        for e in idx.unique().tolist():
            tok, slot = torch.where(idx == e)
            xe = a[tok]
            pe = p + f"mlp.experts.{e}."
            y = lin(pe + "down_proj", F.silu(lin(pe + "gate_proj", xe, W[pe + "gate_proj.weight"])) *
                    lin(pe + "up_proj", xe, W[pe + "up_proj.weight"]), W[pe + "down_proj.weight"])
            out.index_add_(0, tok, y * wk[tok, slot][:, None])
        h = h + out.view(B, T, -1)
    h = rms(h, W["model.norm.weight"], c.eps)
    return (son_lin or (lambda h_, w_: F.linear(h_, w_)))(h, W["lm_head.weight"])


def hf_kur(c: dict, tohum: int) -> dict:
    g = torch.Generator().manual_seed(tohum)
    D, hq, hkv, hd, ff, E, V = (c[k] for k in ("hidden_size", "num_attention_heads", "num_key_value_heads",
                                               "head_dim", "moe_intermediate_size", "num_experts", "vocab_size"))
    r = lambda *s, std=0.02: torch.randn(*s, generator=g) * std  # noqa: E731
    W = {"model.embed_tokens.weight": r(V, D), "model.norm.weight": torch.ones(D), "lm_head.weight": r(V, D)}
    for i in range(c["num_hidden_layers"]):
        p = f"model.layers.{i}."
        W.update({p + "input_layernorm.weight": torch.ones(D), p + "post_attention_layernorm.weight": torch.ones(D),
                  p + "self_attn.q_proj.weight": r(hq * hd, D), p + "self_attn.k_proj.weight": r(hkv * hd, D),
                  p + "self_attn.v_proj.weight": r(hkv * hd, D), p + "self_attn.o_proj.weight": r(D, hq * hd),
                  p + "self_attn.q_norm.weight": torch.ones(hd), p + "self_attn.k_norm.weight": torch.ones(hd),
                  p + "mlp.gate.weight": r(E, D, std=0.006)})
        for e in range(E):
            pe = p + f"mlp.experts.{e}."
            W.update({pe + "gate_proj.weight": r(ff, D), pe + "up_proj.weight": r(ff, D), pe + "down_proj.weight": r(D, ff)})
    return W


def egit(W: dict, c: Cfg, akis: torch.Tensor, adim: int, B: int, T: int, lr: float, aux_a: float, tohum: int):
    P = {k: nn.Parameter(v) for k, v in W.items()}
    opt = torch.optim.AdamW(P.values(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    g = torch.Generator().manual_seed(tohum)
    t0 = time.time()
    for s in range(adim):
        lr_s = lr * min(1.0, (s + 1) / 20) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / adim)))
        for gr in opt.param_groups:
            gr["lr"] = lr_s
        bas = torch.randint(0, len(akis) - T - 1, (B,), generator=g)
        x = torch.stack([akis[b:b + T + 1] for b in bas])
        aux: list = []
        lg = ileri(P, x[:, :-1], c, aux=aux)
        kayip = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1))
        toplam = kayip + aux_a * torch.stack(aux).mean()
        opt.zero_grad(set_to_none=True)
        toplam.backward()
        torch.nn.utils.clip_grad_norm_(P.values(), 1.0)
        opt.step()
        if s % 25 == 0 or s == adim - 1:
            log(f"eğitim {s}/{adim} kayıp {kayip.item():.3f} aux {torch.stack(aux).mean().item():.3f} "
                f"({time.time() - t0:.0f} sn)")
    return {k: v.detach() for k, v in P.items()}


def hf_kaydet(W: dict, hc: dict, sozluk: Path, dizin: Path):
    from safetensors.torch import save_file
    dizin.mkdir(parents=True, exist_ok=True)
    save_file({k: v.to(torch.bfloat16).contiguous() for k, v in W.items()}, str(dizin / "model.safetensors"),
              metadata={"format": "pt"})
    (dizin / "config.json").write_text(json.dumps(hc, indent=2))
    for f in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy(sozluk / f, dizin / f)
    (dizin / "generation_config.json").write_text(json.dumps({"eos_token_id": [151645, 151643]}))


def hf_oku(dizin: Path) -> dict:
    o = jg.HFOkuyucu(dizin)
    return {k: o.al(k) for k in o.harita}


# ------------------------------------------------------------------------------------------------ nicemli başvuru
def a_nicem(x: torch.Tensor) -> torch.Tensor:
    """nicem2b.a_nicem(fwht(x), 8): satır başına Hadamard-128, absmax/127, en yakın çifte yuvarlama."""
    x = jg.fwht(x.float())
    s = (x.abs().amax(-1, keepdim=True) / 127).clamp_min(1e-8)
    return torch.clamp(torch.round(x / s), -127, 127) * s


class W3A8:
    """jif2gguf.rtn_q3 ile aynı kodlar; ölçek fp16 (GGUF'taki sayılar). y = A8(H x) · (q - z) s16."""

    def __init__(self, W: dict, gurultu: float = 0.0, tohum: int = 0):
        self.Wq, self.g, self.gen = {}, gurultu, torch.Generator().manual_seed(tohum)
        for k, v in W.items():
            if k.endswith("_proj.weight") and ".self_attn." in k or ".experts." in k:
                q, S, Z = jg.rtn_q3(v)
                o, n = v.shape
                self.Wq[k[:-7]] = ((q.float().reshape(o, -1, jg.QK) - Z) * S.half().float()).reshape(o, n)

    def __call__(self, ad, h, w):
        if self.g:
            h = h * (1 + self.g * torch.randn(h.shape, generator=self.gen))
        return F.linear(a_nicem(h), self.Wq[ad])


def gguf_fp(gguf, yol: Path, ad: str) -> torch.Tensor:
    """GGUF'taki (nicemli) tensörü çözüp float olarak döndürür (gömme/lm_head başvurusu için)."""
    r = gguf.GGUFReader(str(yol))
    t = next(t for t in r.tensors if t.name == ad)
    a = gguf.quants.dequantize(np.asarray(t.data), t.tensor_type)
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).reshape(int(t.shape[1]), int(t.shape[0]))


@torch.no_grad()
def logit(W, x, c, lin=None, B=2):
    return torch.cat([ileri(W, x[i:i + B], c, lin).float() for i in range(0, len(x), B)]).numpy()


def llama_logit(a, gguf_yol, x, tek=0, kv16=0):
    gir, cik = a.out / "_gir.bin", a.out / "_cik.bin"
    with open(gir, "wb") as f:
        f.write(np.array(x.shape, np.int32).tobytes()); f.write(x.numpy().astype(np.int32).tobytes())
    t0 = time.time()
    r = subprocess.run([a.harness, str(gguf_yol), str(gir), str(cik), str(a.threads), str(tek), str(kv16)],
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-3000:])
    out = np.fromfile(cik, np.float32).reshape(x.shape[0], x.shape[1], -1)
    gir.unlink(); cik.unlink()
    return out, time.time() - t0


def bpb_tok(lg, x):
    """token başına bit (aynı tokenlaştırmada karşılaştırma için; bayt başına değil)."""
    lp = torch.log_softmax(torch.from_numpy(lg[:, :-1]).double(), -1)
    return float(-lp.gather(-1, x[:, 1:, None]).mean() / math.log(2))


def kars(ref, lg, x):
    d = np.abs(lg - ref)
    return {"max_abs": float(d.max()), "ort_abs": float(d.mean()), "logit_std": float(ref.std()),
            "argmax_ayni": float((lg.argmax(-1) == ref.argmax(-1)).mean()),
            "bit_tok_ref": round(bpb_tok(ref, x), 5), "bit_tok_llama": round(bpb_tok(lg, x), 5),
            "bit_tok_fark": float(bpb_tok(lg, x) - bpb_tok(ref, x))}


def ozet(ad, r):
    log(f"[{ad}] max|Δ| {r['max_abs']:.3e} ort|Δ| {r['ort_abs']:.3e} (logit std {r['logit_std']:.2f}) argmax "
        f"{r['argmax_ayni']:.4%} bit/token ref {r['bit_tok_ref']:.5f} llama {r['bit_tok_llama']:.5f}")


def jif2gguf(a, kaynak: Path, cikis: Path, *ek):
    kom = [sys.executable, str(B_ / "jif2gguf.py"), "--llama-cpp", a.llama_cpp, "--hf", str(kaynak),
           "--cikis", str(cikis), *ek]
    r = subprocess.run(kom, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stdout[-2000:] + r.stderr[-3000:])
    return json.loads(r.stdout[r.stdout.index("{"):])


# ------------------------------------------------------------------------------------------------ ana akış
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--llama-cpp", required=True); p.add_argument("--harness", required=True)
    p.add_argument("--sozluk", type=Path, required=True, help="tokenizer.json + tokenizer_config.json dizini")
    p.add_argument("--jsonl", nargs="+", required=True)
    p.add_argument("--reap-betik", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--L", type=int, default=4); p.add_argument("--D", type=int, default=256)
    p.add_argument("--hq", type=int, default=4); p.add_argument("--hkv", type=int, default=1)
    p.add_argument("--ff", type=int, default=128); p.add_argument("--E", type=int, default=128)
    p.add_argument("--K", type=int, default=48); p.add_argument("--topk", type=int, default=8)
    p.add_argument("--adim", type=int, default=300); p.add_argument("--B", type=int, default=8)
    p.add_argument("--T", type=int, default=256); p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--n-sira", type=int, default=8); p.add_argument("--Tc", type=int, default=128)
    p.add_argument("--tek-sira", type=int, default=2)
    p.add_argument("--tohum", type=int, default=0)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.tohum); random.seed(a.tohum)
    torch.set_num_threads(a.threads)
    sonuc: dict = {"ayar": {k: str(v) for k, v in vars(a).items()}}
    sys.path.insert(0, str(Path(a.llama_cpp) / "gguf-py"))
    import gguf
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(a.sozluk / "tokenizer.json"))
    SEP = tok.token_to_id("<|endoftext|>")

    # --- veri: eğitim / kalibrasyon / değerlendirme belgeleri ayrık
    doc = metinler(a.jsonl)
    random.Random(a.tohum).shuffle(doc)
    n = len(doc)
    deger, kalib, egit_d = doc[: n // 7], doc[n // 7: 2 * n // 7], doc[2 * n // 7:]
    for ad_, d in (("deger", deger), ("kalib", kalib)):
        with open(a.out / f"{ad_}.jsonl", "w", encoding="utf-8") as f:
            for t in d:
                f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
    akis = []
    for t in egit_d:
        akis += [SEP] + tok.encode(t, add_special_tokens=False).ids
    akis = torch.tensor(akis)
    dk = []
    for t in deger:
        dk += [SEP] + tok.encode(t, add_special_tokens=False).ids
    dk = torch.tensor(dk)
    x = torch.stack([dk[i * a.Tc:(i + 1) * a.Tc] for i in range(a.n_sira)])        # karşılaştırma pencereleri
    sonuc["veri"] = {"belge": n, "egitim_belge": len(egit_d), "kalib_belge": len(kalib), "deger_belge": len(deger),
                     "egitim_token": len(akis), "deger_token": len(dk), "pencere": list(x.shape)}
    log("veri", sonuc["veri"])

    # --- 1) küçük Qwen3-MoE (gerçek yapı, küçültülmüş boyut) eğit
    hc = dict(jg.QWEN3_30B_A3B)
    hc.update(num_hidden_layers=a.L, hidden_size=a.D, num_attention_heads=a.hq, num_key_value_heads=a.hkv,
              head_dim=128, moe_intermediate_size=a.ff, intermediate_size=a.ff * a.topk, num_experts=a.E,
              num_experts_per_tok=a.topk, router_aux_loss_coef=0.001, output_router_logits=False,
              torch_dtype="bfloat16", bos_token_id=151643, eos_token_id=151645)
    c = Cfg(hc)
    W = egit(hf_kur(hc, a.tohum), c, akis, a.adim, a.B, a.T, a.lr, 1e-2, a.tohum)
    tam = a.out / "hf_128"
    hf_kaydet(W, hc, a.sozluk, tam)
    W = hf_oku(tam)                                                               # bf16'ya yuvarlanmış hali
    sonuc["parametre"] = {"toplam": int(sum(v.numel() for v in W.values())),
                          "uzman": int(sum(v.numel() for k, v in W.items() if ".experts." in k))}

    # --- 2) başvuru = transformers
    from transformers import Qwen3MoeForCausalLM
    hfm = Qwen3MoeForCausalLM.from_pretrained(str(tam), dtype=torch.float32).eval()
    with torch.no_grad():
        lg_hf = hfm(x[:2]).logits.float().numpy()
    lg_biz = logit(W, x[:2], c)
    sonuc["transformers_karsilastirma"] = {"max_abs": float(np.abs(lg_hf - lg_biz).max()), "logit_std": float(lg_hf.std())}
    log("transformers vs başvuru", sonuc["transformers_karsilastirma"])
    del hfm

    # --- 3) REAP (depodaki betik): puanlar + 48 uzmanlı checkpoint + bpb
    reap_out = a.out / "reap"
    kom = [sys.executable, str(a.reap_betik), "--yerel", str(tam), "--eval", str(a.out / "deger.jsonl"),
           "--kalib", str(a.out / "kalib.jsonl"), "--kalib-min-karakter", "200", "--kalib-blok", "64",
           "--kalib-uzunluk", "256", "--pencere", "256", "--adim", "128", "--uzman", str(a.K), "--kaydet", str(a.K),
           "--dtype", "fp32", "--cihaz", "cpu", "--out", str(reap_out)]
    r = subprocess.run(kom, capture_output=True, text=True)
    (a.out / "reap.log").write_text(r.stdout + r.stderr)
    if r.returncode:
        raise RuntimeError(r.stderr[-3000:])
    sonuc["reap"] = json.loads((reap_out / "ozet.json").read_text())["sonuc"]
    log("REAP bpb", sonuc["reap"])
    bud = reap_out / f"budanmis_{a.K}"
    Wb = hf_oku(bud)
    hcb = json.loads((bud / "config.json").read_text())
    cb = Cfg(hcb)
    assert cb.E == a.K

    # budanmış checkpoint = maskeli tam model (REAP ölçümündeki -inf maskesi)
    puan = json.loads((reap_out / "reap_puanlari.json").read_text())
    maskeler = {i: torch.tensor([e in set(puan[str(i)]["tutulan"][str(a.K)]) for e in range(c.E)]) for i in range(c.L)}
    lg_mask = np.concatenate([_maskeli_ileri(W, x[i0:i0 + 2], c, maskeler) for i0 in range(0, len(x), 2)])
    ref_b = logit(Wb, x, cb)
    sonuc["budama_esdegerligi"] = {"maskeli_vs_budanmis_max_abs": float(np.abs(lg_mask - ref_b).max())}
    log("maskeli 128 vs fiziksel 48", sonuc["budama_esdegerligi"])
    ref_tam = logit(W, x, c)
    sonuc["bit_tok"] = {"tam_128": round(bpb_tok(ref_tam, x), 5), "budanmis_48": round(bpb_tok(ref_b, x), 5)}

    # --- 4) dönüştür: budanmış checkpoint'ten ve budanmamış + --reap'ten (bit bit aynı olmalı)
    g_kesin = a.out / "q3_kesin.gguf"                                         # gömme/lm_head f32: kesin eşdeğerlik
    sonuc["donusturucu_kesin"] = jif2gguf(a, bud, g_kesin, "--gomme-tip", "f32", "--cikis-tip", "f32")
    g_dag = a.out / "q3_dagitim.gguf"                                         # varsayılan: q4_k / q6_k
    sonuc["donusturucu_dagitim"] = jif2gguf(a, bud, g_dag)
    g_reap = a.out / "q3_dagitim_reap.gguf"
    sonuc["donusturucu_reap"] = jif2gguf(a, tam, g_reap, "--reap", str(reap_out / "reap_puanlari.json"),
                                         "--uzman", str(a.K))
    r1, r2 = gguf.GGUFReader(str(g_dag)), gguf.GGUFReader(str(g_reap))
    ayni = all(t1.name == t2.name and t1.tensor_type == t2.tensor_type and np.array_equal(np.asarray(t1.data), np.asarray(t2.data))
               for t1, t2 in zip(r1.tensors, r2.tensors)) and len(r1.tensors) == len(r2.tensors)
    sonuc["budanmis_vs_reap_dosyasi_tensorler_ayni"] = bool(ayni)
    log("budanmış checkpoint ve --reap ile dönüştürme tensörleri aynı:", ayni)

    # --- 5) llama.cpp'nin kendi dönüştürücüsü (f32): üst veri/sözlük ve qwen3moe grafiği
    g_resmi = a.out / "resmi_f32.gguf"
    r = subprocess.run([sys.executable, str(Path(a.llama_cpp) / "convert_hf_to_gguf.py"), str(bud), "--outtype", "f32",
                        "--outfile", str(g_resmi)], capture_output=True, text=True)
    (a.out / "resmi_donusum.log").write_text(r.stdout + r.stderr)
    if r.returncode:
        raise RuntimeError(r.stderr[-3000:])
    rr = gguf.GGUFReader(str(g_resmi))
    kv_fark = {}
    for k, f in rr.fields.items():
        if k.startswith("GGUF.") or k in ("general.file_type", "general.name", "general.quantization_version") or \
                k.startswith("general.") and k not in r1.fields:
            continue
        if k not in r1.fields:
            kv_fark[k] = "bizde yok"
            continue
        v1, v2 = f.contents(), r1.fields[k].contents()
        if v1 != v2:
            kv_fark[k] = "farklı" if isinstance(v1, list) else f"resmi {v1!r} / biz {v2!r}"
    bizde_fazla = [k for k in r1.fields if k not in rr.fields and not k.startswith(("GGUF.", "jifraf.", "general."))]
    sonuc["resmi_donusturucuyle_ust_veri"] = {"farkli_ya_da_eksik": kv_fark, "bizde_fazla": bizde_fazla,
                                              "tensor_adlari_ayni": sorted(t.name for t in rr.tensors) ==
                                              sorted(t.name for t in r1.tensors)}
    log("resmi dönüştürücüyle üst veri:", sonuc["resmi_donusturucuyle_ust_veri"])
    lg, _ = llama_logit(a, g_resmi, x)
    sonuc["resmi_f32_vs_torch"] = kars(ref_b, lg, x)
    ozet("resmi f32 GGUF vs PyTorch", sonuc["resmi_f32_vs_torch"])

    # --- 6) Q3_H128: llama.cpp vs PyTorch W3A8_H
    q = W3A8(Wb)
    ref_q = logit(Wb, x, cb, q)
    sonuc["bit_tok"]["budanmis_48_w3a8h"] = round(bpb_tok(ref_q, x), 5)
    lg, sn = llama_logit(a, g_kesin, x)
    lg_tek, _ = llama_logit(a, g_kesin, x[:a.tek_sira], tek=1)
    lg_kv16, _ = llama_logit(a, g_kesin, x, kv16=1)
    gur = logit(Wb, x, cb, W3A8(Wb, gurultu=2.0 ** -23))
    sonuc["kesin"] = {"toplu": kars(ref_q, lg, x), "tek_tek": kars(ref_q[:a.tek_sira], lg_tek, x[:a.tek_sira]),
                      "toplu_kv_f16": kars(ref_q, lg_kv16, x), "gurultu_tabani": kars(ref_q, gur, x),
                      "tek_tek_vs_toplu_max_abs": float(np.abs(lg_tek - lg[:a.tek_sira]).max()),
                      "llama_sn": round(sn, 2)}
    for k in ("toplu", "tek_tek", "toplu_kv_f16", "gurultu_tabani"):
        ozet(f"Q3_H128 gömme/lm_head f32: {k}", sonuc["kesin"][k])
    # dağıtım türleri: başvuruda gömme ve lm_head GGUF'tan çözülmüş değerler (lm_head etkinliği llama.cpp'de Q8_K)
    Wd = dict(Wb)
    Wd["model.embed_tokens.weight"] = gguf_fp(gguf, g_dag, "token_embd.weight")
    Wd["lm_head.weight"] = gguf_fp(gguf, g_dag, "output.weight")
    ref_d = logit(Wd, x, cb, q)
    lg_d, _ = llama_logit(a, g_dag, x)
    lg_dt, _ = llama_logit(a, g_dag, x[:a.tek_sira], tek=1)
    sonuc["dagitim"] = {"toplu": kars(ref_d, lg_d, x), "tek_tek": kars(ref_d[:a.tek_sira], lg_dt, x[:a.tek_sira]),
                        "gomme_lm_head_nicem_bit_tok_etkisi": float(bpb_tok(ref_d, x) - bpb_tok(ref_q, x)),
                        "gguf_mb": round(g_dag.stat().st_size / 2**20, 2),
                        "kesin_gguf_mb": round(g_kesin.stat().st_size / 2**20, 2)}
    sonuc["bit_tok"]["budanmis_48_w3a8h_q4k_q6k"] = round(bpb_tok(ref_d, x), 5)
    sonuc["bit_tok"]["llama_dagitim"] = round(bpb_tok(lg_d, x), 5)
    for k in ("toplu", "tek_tek"):
        ozet(f"Q3_H128 + q4_k/q6_k: {k}", sonuc["dagitim"][k])

    # --- 7) sözlük: llama.cpp tokenizasyonu = HF tokenizers
    tokb = Path(a.llama_cpp) / "build" / "bin" / "llama-tokenize"
    esit, top_, ornek = 0, 0, None
    for t in deger:
        beklenen = tok.encode(t, add_special_tokens=False).ids
        r = subprocess.run([str(tokb), "-m", str(g_dag), "-p", t, "--ids", "--no-bos", "--log-disable"],
                           capture_output=True, text=True)
        try:
            al = json.loads(r.stdout.strip().splitlines()[-1])
        except Exception:
            al = None
        top_ += 1
        if al == beklenen:
            esit += 1
        elif ornek is None:
            ornek = {"metin": t[:80], "hf": beklenen[:20], "llama": (al or [])[:20]}
    sonuc["sozluk"] = {"belge": top_, "ayni": esit, "ilk_fark": ornek}
    log("sözlük", sonuc["sozluk"])

    for f in (g_kesin, g_reap, g_resmi):
        f.unlink(missing_ok=True)
    (a.out / "q3moe_dogrula.json").write_text(json.dumps(sonuc, indent=1, ensure_ascii=False))
    log("bitti", a.out / "q3moe_dogrula.json")


@torch.no_grad()
def _maskeli_ileri(W, x, c, maskeler):
    """REAP ölçümündeki gibi: budanan uzmanların router logit'i -inf (128 uzmanlı model)."""
    asil = F.linear

    def lin_kanca(h, w, *ar):
        y = asil(h, w, *ar)
        for i, m in maskeler.items():
            if w is W[f"model.layers.{i}.mlp.gate.weight"]:
                return y.masked_fill(~m, float("-inf"))
        return y
    F.linear = lin_kanca
    try:
        return ileri(W, x, c, lin=lambda ad, h, w: asil(h, w)).float().numpy()
    finally:
        F.linear = asil


if __name__ == "__main__":
    main()
