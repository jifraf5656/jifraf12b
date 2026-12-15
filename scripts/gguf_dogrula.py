"""GGUF (Q3_H128) çıktısının PyTorch ile aynı olduğunu küçük modellerde doğrular.

Küçük yoğun ve küçük MoE JifrafLM (gerçek mimari sınıfı: GQA, q/k-norm, NEOX RoPE, SwiGLU; MoE'de 1 yoğun katman,
sigmoid yönlendirme + expert_bias, ortak uzman) kısa eğitilir, W3A8_H GPTQ (ve GPTQ+QAT) ile nicemlenir, jif2gguf.py ile
GGUF'a çevrilir ve llama.cpp logitleri (jif_logits) PyTorch logitleriyle aynı pencerelerde karşılaştırılır.

GGUF ölçekleri fp16 tutar. Bu yüzden eşdeğerlik referansı ölçekleri fp16'ya yuvarlanmış PyTorch modelidir
(w = (q - z) * fp16(s)); fp32 ölçekli asıl modelle farkı ayrıca bpb olarak raporlanır.

Kullanım: python gguf_dogrula.py --jsonl ... --out OUT --llama-cpp LLAMA_DIZINI --harness jif_logits
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import subprocess
import sys
import time
from dataclasses import asdict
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
import nicem_moe as nm  # noqa: E402
from nicem_kucuk import SEP, akis, kod, metin_oku, parcala  # noqa: E402
from nicem_moe_kucuk import egit  # noqa: E402


@torch.no_grad()
def _yuvarla16(W, S, Z, bit=3):
    sh = W.shape
    Wg = W.reshape(*S.shape[:-1], -1)
    q = torch.clamp(torch.round(Wg / S) + Z, 0, 2 ** bit - 1)
    assert torch.equal((q - Z) * S, Wg), "ızgara dışı ağırlık"
    return ((q - Z) * S.half().float()).reshape(sh)


@torch.no_grad()
def olcek16(m):
    """Ölçekleri fp16'ya yuvarlanmış kopya (GGUF'taki sayılarla aynı)."""
    m = copy.deepcopy(m)
    n = 0
    for mod in m.modules():
        if isinstance(mod, ng.QLinG):
            mod.w.copy_(_yuvarla16(mod.w, mod.s, mod.z)); n += 1
        elif isinstance(mod, nm.QBank):
            for k in ("1", "3", "2"):
                w = getattr(mod, "w" + k)
                w.copy_(_yuvarla16(w, getattr(mod, "s" + k), getattr(mod, "z" + k))); n += 1
    assert n > 0
    return m


@torch.no_grad()
def torch_logit(m, x, B=4):
    return torch.cat([m.final_logits(m.hidden(x[i:i + B])).float() for i in range(0, len(x), B)]).numpy()


@torch.no_grad()
def gurultu_logit(m, x, eps=2.0 ** -23, tohum=0):
    """Gürültü tabanı: A8 nicemleyicisinin girdisine fp32 makine duyarlığı düzeyinde (göreli 2^-23) gürültü eklenmiş
    PyTorch logitleri. Toplama sırası farkı tek başına bu kadar sapma üretir (int8 yuvarlama sınırında kodlar değişir)."""
    g = torch.Generator().manual_seed(tohum)
    asil = nicem2b.a_nicem

    def gur(t, b):
        return asil(t * (1 + eps * torch.randn(t.shape, generator=g)), b)

    nicem2b.a_nicem = nm.a_nicem = gur
    try:
        return torch_logit(m, x)
    finally:
        nicem2b.a_nicem = nm.a_nicem = asil


def llama_logit(a, gguf, x, tek=0, kv16=0):
    gir, cik = a.out / "_gir.bin", a.out / "_cik.bin"
    with open(gir, "wb") as f:
        f.write(np.array(x.shape, np.int32).tobytes()); f.write(x.numpy().astype(np.int32).tobytes())
    t0 = time.time()
    r = subprocess.run([a.harness, str(gguf), str(gir), str(cik), str(a.threads), str(tek), str(kv16)],
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-3000:])
    out = np.fromfile(cik, np.float32).reshape(x.shape[0], x.shape[1], -1)
    gir.unlink(); cik.unlink()
    return out, time.time() - t0


def bpb(lg, x):
    lp = torch.log_softmax(torch.from_numpy(lg[:, :-1]).double(), -1)
    nll = -lp.gather(-1, x[:, 1:, None]).squeeze(-1)
    return float(nll.mean() / math.log(2))


def kars(ref, lg, x):
    d = np.abs(lg - ref)
    return {"max_abs": float(d.max()), "ort_abs": float(d.mean()), "logit_std": float(ref.std()),
            "argmax_ayni": float((lg.argmax(-1) == ref.argmax(-1)).mean()),
            "bpb_ref": round(bpb(ref, x), 5), "bpb_llama": round(bpb(lg, x), 5),
            "bpb_fark": float(bpb(lg, x) - bpb(ref, x))}


def donustur(a, ad, m, cfg, rtn=False):
    ck = a.out / f"{ad}.pt"
    torch.save({"cfg": asdict(cfg), "sd": m.state_dict(), "logit_bias": None}, ck)
    gg = a.out / f"{ad}.gguf"
    kom = [sys.executable, str(B_ / "jif2gguf.py"), "--llama-cpp", a.llama_cpp, "--ckpt", str(ck), "--cikis", str(gg)]
    if rtn:
        kom.append("--rtn")
    r = subprocess.run(kom, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stdout[-2000:] + r.stderr[-3000:])
    ck.unlink()
    st = json.loads(r.stdout[r.stdout.index("{"):])
    return gg, st


def dogrula(a, ad, m_q, cfg, x, sonuc, rtn=False, m_kaynak=None):
    """m_q: nicem PyTorch modeli (fp32 ölçek). rtn=True: m_kaynak tam duyarlık, nicemleme dönüştürücüde (--rtn)."""
    print(f"[{ad}] dönüştürülüyor", flush=True)
    gg, st = donustur(a, ad, m_kaynak if rtn else m_q, cfg, rtn)
    m16 = olcek16(m_q)
    ref32, ref16 = torch_logit(m_q, x), torch_logit(m16, x)
    lg, sn = llama_logit(a, gg, x)
    nt = a.tek_sira
    lg_tek, sn_tek = llama_logit(a, gg, x[:nt], tek=1)
    lg_kv16, _ = llama_logit(a, gg, x, kv16=1)
    gur = gurultu_logit(m16, x)
    r = {"gguf_mb": round(gg.stat().st_size / 2 ** 20, 2), "donusturucu": st,
         "toplu": kars(ref16, lg, x), "tek_tek": kars(ref16[:nt], lg_tek, x[:nt]),
         "toplu_kv_f16": kars(ref16, lg_kv16, x),
         "torch_gurultu_tabani": kars(ref16, gur, x),
         "tek_tek_vs_toplu_max_abs": float(np.abs(lg_tek - lg[:nt]).max()),
         "bpb_torch_fp32_olcek": round(bpb(ref32, x), 5), "bpb_torch_fp16_olcek": round(bpb(ref16, x), 5),
         "fp16_olcek_bpb_etkisi": float(bpb(ref16, x) - bpb(ref32, x)),
         "llama_sure_sn": {"toplu": round(sn, 2), "tek_tek": round(sn_tek, 2)}}
    sonuc[ad] = r
    t, tt = r["toplu"], r["tek_tek"]
    print(f"[{ad}] toplu: max|Δ| {t['max_abs']:.2e} ort|Δ| {t['ort_abs']:.2e} (logit std {t['logit_std']:.2f}) "
          f"argmax {t['argmax_ayni']:.4%} bpb torch {t['bpb_ref']:.5f} llama {t['bpb_llama']:.5f}; "
          f"tek tek max|Δ| {tt['max_abs']:.2e}; gürültü tabanı (torch'a karşı torch) max|Δ| "
          f"{r['torch_gurultu_tabani']['max_abs']:.2e} ort|Δ| {r['torch_gurultu_tabani']['ort_abs']:.2e} argmax "
          f"{r['torch_gurultu_tabani']['argmax_ayni']:.4%}; fp16 ölçek etkisi {r['fp16_olcek_bpb_etkisi']:+.5f} bpb", flush=True)
    if not a.gguf_tut:
        gg.unlink()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jsonl", nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--llama-cpp", required=True); p.add_argument("--harness", required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--d", type=int, default=256); p.add_argument("--L", type=int, default=4)
    p.add_argument("--ffn", type=int, default=768)
    p.add_argument("--T", type=int, default=256); p.add_argument("--B", type=int, default=24)
    p.add_argument("--yogun-adim", type=int, default=400); p.add_argument("--moe-adim", type=int, default=300)
    p.add_argument("--qat-adim", type=int, default=40); p.add_argument("--kalib-n", type=int, default=64)
    p.add_argument("--n-sira", type=int, default=16); p.add_argument("--tek-sira", type=int, default=2)
    p.add_argument("--gguf-tut", action="store_true")
    p.add_argument("--tohum", type=int, default=0)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.tohum); random.seed(a.tohum)
    torch.set_num_threads(a.threads)
    konf = nicem2b.KONF["W3A8_H"]

    metinler = metin_oku(a.jsonl)
    random.Random(a.tohum).shuffle(metinler)
    nd = max(20, int(len(metinler) * 0.15))
    deger, egit_m = metinler[:nd], metinler[nd:]
    ni = max(10, nd // 2)
    izle, egit_m = egit_m[:ni], egit_m[ni:]
    a_e = akis([kod(t) for t in egit_m])
    x_i = parcala(akis([kod(t) for t in izle]), a.T + 1)
    x = parcala(akis([kod(t) for t in deger]), a.T)[:a.n_sira]        # değerlendirme pencereleri (eğitimde yok)
    g = torch.Generator().manual_seed(a.tohum)
    kalib = parcala(a_e, a.T, a.kalib_n, g)
    print(f"[veri] eğitim {len(a_e)} bayt, değerlendirme {tuple(x.shape)}", flush=True)
    sonuc = {"ayar": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}}

    hc = {"num_hidden_layers": a.L, "hidden_size": a.d, "num_attention_heads": a.d // 64, "num_key_value_heads": max(1, a.d // 128),
          "head_dim": 64, "intermediate_size": a.ffn, "rope_theta": 10000.0, "tie_word_embeddings": False, "vocab_size": SEP + 1}
    cfg = eq0.qwen_cfg(hc, vocab=SEP + 1, tie=False)

    # --- yoğun
    fp = JifrafLM(cfg)
    egit(fp, a_e, x_i, a.yogun_adim, 2e-3, a.B, a.T, g, "yogun")
    sonuc["yogun_fp_bpb"] = round(bpb(torch_logit(fp, x), x), 5)
    dogrula(a, "yogun_rtn_donusturucude", ng.rtn_uygula(copy.deepcopy(fp), konf), cfg, x, sonuc, rtn=True, m_kaynak=fp)
    gq = ng.gptq_uygula(copy.deepcopy(fp), kalib, konf)
    dogrula(a, "yogun_gptq", gq, cfg, x, sonuc)
    qa = ng.qat_uygula(copy.deepcopy(gq), fp, kalib, adim=a.qat_adim, B=8)
    dogrula(a, "yogun_gptq_qat", qa, cfg, x, sonuc)

    # --- MoE: 1 yoğun katman + 16 uzman top-4 + ortak uzman, sigmoid + expert_bias
    cfg_m = cfg.with_(name="kucuk_moe", n_dense_layers=1, n_experts=16, top_k=4, d_expert=128, d_shared=128,
                      expert_bank=True, aux_alpha=1e-2)
    mo = JifrafLM(cfg_m)
    egit(mo, a_e, x_i, a.moe_adim, 2e-3, 8, a.T, g, "moe", moe=True, bias_hiz=1e-3, son=True)
    sd = mo.state_dict()                      # eğitimden kalan grafik tensörleri olmadan temiz kopya
    mo = JifrafLM(cfg_m); mo.load_state_dict(sd); mo.eval()
    with torch.no_grad():
        eb = [b.ffn.expert_bias.abs().max().item() for b in mo.blocks if b.is_moe]
    sonuc["moe_expert_bias_maks"] = eb
    sonuc["moe_fp_bpb"] = round(bpb(torch_logit(mo, x), x), 5)
    mq, _ = nm.gptq_uygula_moe(copy.deepcopy(mo), kalib, konf)
    dogrula(a, "moe_gptq", mq, cfg_m, x, sonuc)

    (a.out / "gguf_dogrula.json").write_text(json.dumps(sonuc, indent=1, ensure_ascii=False))
    print("[bitti]", a.out / "gguf_dogrula.json", flush=True)


if __name__ == "__main__":
    main()
