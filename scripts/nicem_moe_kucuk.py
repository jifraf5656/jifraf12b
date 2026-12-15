"""Küçük MoE CPU testi: banka düzenli uzmanlarda W3A8 + Hadamard-128, RTN / GPTQ (yalnız yönlendirilmiş Hessian) /
GPTQ + seyrek uzman çözümü (zorlanmış yönlendirme Hessian'ına büzülme), nicem_moe.py.

Test yatağı faz 2'nin küçük ölçekli kopyası (raporlar/faz2_moe_plan.md):
1. Yoğun JifrafLM (qwen3_yogun: GQA, q/k-norm, SwiGLU), bayt sözlük, nicem_kucuk.py ile aynı veri bölmesi; eğitilir.
2. Upcycling (scripts/dense2moe.py'nin PyTorch eşi): her FFN 8 dilime bölünür, her dilim 8 kopya -> 64 uzman, top-8,
   ortak uzman yok, banka düzeni (expert_bank). w2 x8, router N(0, 0,01^2), 0. kopyalara öncelik (seçim bias'ı).
   Eşdeğerlik testi (sıfır router, Drop öncesi): MoE çıktısı yoğunla aynı olmalı. Sonra Drop-Upcycling r=0,2 (1-7. kopya).
3. Kısa MoE eğitimi (yük dengeleme kaybı + DeepSeek seçim bias'ı güncellemesi): yük dengesiz kalır, seyrek uzmanlar olur.
4. Nicemleme ve ölçü: TR bpb (eq0.kayan_olc, belge düzeyi eşli bootstrap) + ayrık tokenlarda uzman başı göreli çıktı
   hatası, kalibrasyon token sayısına göre gruplanmış.

Fark: JifrafLM router'ı sigmoid + seçim bias'ı; faz 2 (MaxText qwen3_moe) softmax + norm_topk_prob. Seçim/kapı kuralı
nicem_moe.yonlendir'de tek yerde.

Kullanım: python nicem_moe_kucuk.py --jsonl a.jsonl ... --out OUT [--egit-adim 450] [--moe-adim 300]
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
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


def egit(m, a_e, x_i, adim, lr, B, T, g, log_ad, moe=False, aux_w=1e-2, z_w=1e-3, bias_hiz=0.0, son=False):
    """AdamW, ısınma + kosinüs; izleme kümesinde en iyi durumu (son=True: son durumu) döndürür."""
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    isin = max(1, min(100, adim // 10))
    en_iyi, en_sd = float("inf"), None
    t0 = time.time()
    m.train()
    for s in range(adim):
        k = (s + 1) / isin if s < isin else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - isin) / max(1, adim - isin)))
        for pg in opt.param_groups:
            pg["lr"] = lr * k
        x = parcala(a_e, T + 1, B, g)
        m._aux, m._z = 0.0, 0.0
        lg = m.final_logits(m.hidden(x[:, :-1]))
        ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1))
        loss = ce + (aux_w * m._aux + z_w * m._z if moe else 0.0)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if moe and bias_hiz:
            for b in m.blocks:
                if b.is_moe:
                    b.ffn.update_bias(bias_hiz)
        if (s + 1) % 50 == 0 or s + 1 == adim:
            m.eval()
            with torch.no_grad():
                li = F.cross_entropy(m.final_logits(m.hidden(x_i[:, :-1])).reshape(-1, SEP + 1), x_i[:, 1:].reshape(-1)).item()
            m.train()
            if li < en_iyi:
                en_iyi, en_sd = li, copy.deepcopy(m.state_dict())
            print(f"[{log_ad}] adım {s + 1} eğitim {ce.item() / math.log(2):.3f} izleme {li / math.log(2):.3f} bpb "
                  f"{time.time() - t0:.0f} sn", flush=True)
    if not son:
        m.load_state_dict(en_sd)
    m.eval()
    print(f"[{log_ad}] en iyi izleme {en_iyi / math.log(2):.4f} bpb; {'son' if son else 'en iyi'} durum kullanılıyor (izleme {li / math.log(2):.4f})", flush=True)
    return {"en_iyi_izleme_bpb": en_iyi / math.log(2), "son_izleme_bpb": li / math.log(2), "kullanilan": "son" if son else "en_iyi"}


@torch.no_grad()
def upcycle(yogun, cfg_moe, n_dilim: int, oncelik: float, router_std: float, tohum: int):
    """dense2moe.upcycle'ın PyTorch/banka eşi. Drop uygulanmaz (eşdeğerlik testinden sonra drop_upcycle)."""
    m = JifrafLM(cfg_moe)
    sd = {k: v for k, v in yogun.state_dict().items() if ".ffn." not in k}
    eksik = m.load_state_dict(sd, strict=False)
    assert all(".ffn." in k for k in eksik.missing_keys), eksik
    g = torch.Generator().manual_seed(tohum)
    E = cfg_moe.n_experts
    for yb, mb in zip(yogun.blocks, m.blocks):
        W1, W3, W2 = yb.ffn.w1.weight, yb.ffn.w3.weight, yb.ffn.w2.weight        # (F, d) (F, d) (d, F)
        f = W1.shape[0] // n_dilim
        bank = mb.ffn.experts
        for e in range(E):
            s = e % n_dilim
            bank.w1[e] = W1[s * f:(s + 1) * f].T
            bank.w3[e] = W3[s * f:(s + 1) * f].T
            bank.w2[e] = W2[:, s * f:(s + 1) * f].T * n_dilim
        if router_std > 0:
            mb.ffn.router.weight.normal_(0.0, router_std, generator=g)
        else:
            mb.ffn.router.weight.zero_()
        mb.ffn.expert_bias.zero_()
        mb.ffn.expert_bias[:n_dilim] = oncelik
    return m


@torch.no_grad()
def drop_upcycle(m, yogun, n_dilim: int, r: float, tohum: int):
    """Drop-Upcycling: 1-7. kopyalarda ara nöronların r oranı yoğun matrisin (katman başına) ort/std'siyle yeniden çekilir."""
    g = torch.Generator().manual_seed(tohum + 7)
    for yb, mb in zip(yogun.blocks, m.blocks):
        bank = mb.ffn.experts
        E, f = bank.E, bank.hidden
        k = int(round(r * f))
        st = [(w.mean().item(), w.std().item()) for w in (yb.ffn.w1.weight, yb.ffn.w3.weight)]
        st.append((yb.ffn.w2.weight.mean().item() * n_dilim, yb.ffn.w2.weight.std().item() * n_dilim))
        for e in range(n_dilim, E):
            idx = torch.randperm(f, generator=g)[:k]
            bank.w1[e][:, idx] = torch.randn(bank.d, k, generator=g) * st[0][1] + st[0][0]
            bank.w3[e][:, idx] = torch.randn(bank.d, k, generator=g) * st[1][1] + st[1][0]
            bank.w2[e][idx, :] = torch.randn(k, bank.d, generator=g) * st[2][1] + st[2][0]


def eslesik_fark(nll, ref, bayt, tohum=0):
    rng = np.random.default_rng(tohum)
    d = (nll - ref) / math.log(2)
    bs = [d[i].sum() / bayt[i].sum() for i in (rng.integers(0, len(d), len(d)) for _ in range(2000))]
    return round(float(d.sum() / bayt.sum()), 4), [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jsonl", nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--d", type=int, default=256); p.add_argument("--L", type=int, default=6)
    p.add_argument("--ffn", type=int, default=1024)
    p.add_argument("--dilim", type=int, default=8); p.add_argument("--kopya", type=int, default=8)
    p.add_argument("--T", type=int, default=256); p.add_argument("--B", type=int, default=24)
    p.add_argument("--egit-adim", type=int, default=450); p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--moe-adim", type=int, default=600); p.add_argument("--moe-lr", type=float, default=3e-4)
    p.add_argument("--moe-en-iyi", action="store_true", help="erken durdurma (varsayılan: son durum; küçük veride MoE "
                   "erken aşırı uyar ve en iyi adımda yönlendirme henüz çeşitlenmemiştir)")
    p.add_argument("--moe-B", type=int, default=8, help="CPU belleği: 64 uzmanlı döngü yolunda B=24 taşıyor")
    p.add_argument("--oncelik", type=float, default=0.5); p.add_argument("--drop", type=float, default=0.2)
    p.add_argument("--bias-hiz", type=float, default=1e-3); p.add_argument("--aux", type=float, default=1e-2)
    p.add_argument("--deger-oran", type=float, default=0.15)
    p.add_argument("--kalib-n", type=int, default=128)
    p.add_argument("--lam", type=float, default=1.0); p.add_argument("--zorla-n", type=int, default=4096)
    p.add_argument("--lam-tara", default="0.25,1,4", help="uzman hatası (vekil ölçü) için lam taraması; bpb değil")
    p.add_argument("--tohum", type=int, default=0)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.tohum); random.seed(a.tohum)
    konf = nicem2b.KONF["W3A8_H"]

    # --- veri: nicem_kucuk.py ile aynı bölme
    metinler = metin_oku(a.jsonl)
    random.Random(a.tohum).shuffle(metinler)
    nd = max(20, int(len(metinler) * a.deger_oran))
    deger, egit_m = metinler[:nd], metinler[nd:]
    ni = max(10, nd // 2)
    izle, egit_m = egit_m[:ni], egit_m[ni:]
    docs_d = [kod(t) for t in deger]
    bayt = np.array([len(d) for d in docs_d], dtype=np.float64)
    a_e = akis([kod(t) for t in egit_m])
    x_i = parcala(akis([kod(t) for t in izle]), a.T + 1)
    x_d = parcala(akis(docs_d), a.T)                       # uzman hatası için ayrık tokenlar
    print(f"[moe] {len(egit_m)} eğitim belgesi ({len(a_e)} bayt), {len(deger)} değerlendirme belgesi ({bayt.sum():.0f} bayt)",
          flush=True)

    # --- 1. yoğun model
    hc = {"num_hidden_layers": a.L, "hidden_size": a.d, "num_attention_heads": a.d // 64, "num_key_value_heads": max(1, a.d // 128),
          "head_dim": 64, "intermediate_size": a.ffn, "rope_theta": 10000.0, "tie_word_embeddings": False, "vocab_size": SEP + 1}
    cfg = eq0.qwen_cfg(hc, vocab=SEP + 1, tie=False)
    g = torch.Generator().manual_seed(a.tohum)
    pt_y = a.out / "yogun.pt"
    yogun = JifrafLM(cfg)
    if pt_y.exists():
        yogun.load_state_dict(torch.load(pt_y)); yogun.eval()
        print("[yogun] kayıtlı model yüklendi", flush=True)
    else:
        print(f"[yogun] {sum(p.numel() for p in yogun.parameters()) / 1e6:.2f} M parametre", flush=True)
        egit(yogun, a_e, x_i, a.egit_adim, a.lr, a.B, a.T, g, "yogun")
        torch.save(yogun.state_dict(), pt_y)

    # --- 2. upcycling + eşdeğerlik testi + Drop
    E = a.dilim * a.kopya
    cfg_m = cfg.with_(name="kucuk_moe", n_dense_layers=0, n_experts=E, top_k=a.dilim, d_expert=a.ffn // a.dilim,
                      d_shared=0, expert_bank=True, aux_alpha=a.aux)
    pt_m = a.out / "moe.pt"
    if pt_m.exists():
        moe = JifrafLM(cfg_m); moe.load_state_dict(torch.load(pt_m)); moe.eval()
        print("[moe] kayıtlı model yüklendi", flush=True)
        esd = json.loads((a.out / "upcycle.json").read_text())
    else:
        sifir = upcycle(yogun, cfg_m, a.dilim, a.oncelik, 0.0, a.tohum).eval()
        with torch.no_grad():
            x = x_i[:4, :-1]
            d_logit = (sifir.final_logits(sifir.hidden(x)) - yogun.final_logits(yogun.hidden(x))).abs().max().item()
        moe = upcycle(yogun, cfg_m, a.dilim, a.oncelik, 0.01, a.tohum)
        drop_upcycle(moe, yogun, a.dilim, a.drop, a.tohum)
        moe.eval()
        with torch.no_grad():
            l0 = F.cross_entropy(moe.final_logits(moe.hidden(x_i[:, :-1])).reshape(-1, SEP + 1), x_i[:, 1:].reshape(-1)).item()
        esd = {"esdeger_max_dlogit": d_logit, "adim0_izleme_bpb": l0 / math.log(2)}
        print(f"[upcycle] eşdeğerlik (sıfır router, drop öncesi) max|Δlogit| {d_logit:.2e}; drop sonrası adım 0 izleme "
              f"{l0 / math.log(2):.4f} bpb", flush=True)
        assert d_logit < 1e-3, d_logit
        esd["moe_egitim"] = egit(moe, a_e, x_i, a.moe_adim, a.moe_lr, a.moe_B, a.T, g, "moe", moe=True,
                                             aux_w=a.aux, bias_hiz=a.bias_hiz, son=not a.moe_en_iyi)
        torch.save(moe.state_dict(), pt_m)
        (a.out / "upcycle.json").write_text(json.dumps(esd, indent=1))

    def taze():
        mm = JifrafLM(cfg_m); mm.load_state_dict(moe.state_dict()); return mm.eval()

    # --- 3. kalibrasyon ve uzman başı sayımlar
    gk = torch.Generator().manual_seed(a.tohum + 1)
    kalib = parcala(a_e, a.T, a.kalib_n, gk)
    say = nm.kalib_sayim(moe, kalib)
    D, H = a.d, a.ffn // a.dilim
    seyrek = {bi: (c < D) for bi, c in say.items()}
    tum = torch.stack([say[bi] for bi in sorted(say)])
    ort_pay = tum.float() / tum.sum(-1, keepdim=True)
    ozet_say = {
        "kalib_token": int(kalib.numel()), "atama_uzman_basi_ort": float(tum.float().mean()),
        "uzman_basi_min_medyan_max": [int(tum.min()), int(tum.median()), int(tum.max())],
        "n<H(128)": int((tum < H).sum()), "n<D(256)": int((tum < D).sum()), "n=0": int((tum == 0).sum()),
        "olu(pay<0.1/E)": int((ort_pay < 0.1 / E).sum()), "toplam_uzman": int(tum.numel()),
        "katman_basi_n<D": [int(s.sum()) for s in seyrek.values()],
    }
    print("[kalib]", json.dumps(ozet_say), flush=True)
    (a.out / "kalib_sayim.json").write_text(json.dumps({"ozet": ozet_say, "sayim": {bi: c.tolist() for bi, c in say.items()}}))

    # --- 4. nicemleme
    sonuc, nll_d, hatalar = {}, {}, {}
    olc = dict(pencere=a.T, adim=a.T // 2, B=8)

    def kaydet():
        (a.out / "nicem_moe_ozet.json").write_text(json.dumps({"upcycle": esd, "kalib": ozet_say, "bpb": sonuc}, indent=1))

    def olc_ve_kaydet(ad, mm, t, karsi=()):
        with torch.no_grad():
            r, nll = ng.bpb_olc(mm, docs_d, SEP, bayt, ref_nll=nll_d.get("fp"), **olc)
        for k in karsi:
            if k in nll_d:
                r[f"d_{k}"], r[f"d_{k}_aralik95"] = eslesik_fark(nll, nll_d[k], bayt)
        r["sn"] = round(time.time() - t)
        nll_d[ad] = nll
        sonuc[ad] = r
        print(f"[nicem] {ad} {json.dumps(r)}", flush=True)
        kaydet()

    t = time.time(); olc_ve_kaydet("fp", moe, t)
    calis = [
        ("W3A8_H", lambda: nm.rtn_uygula_moe(taze(), konf), ()),
        ("W3A8_H_GPTQ_ROTA", lambda: nm.gptq_uygula_moe(taze(), kalib, konf, "rota")[0], ("W3A8_H",)),
        ("W3A8_H_GPTQ_PAYLAS", lambda: nm.gptq_uygula_moe(taze(), kalib, konf, "paylas", lam=a.lam, zorla_n=a.zorla_n)[0],
         ("W3A8_H", "W3A8_H_GPTQ_ROTA")),
        # yalnız seyrek uzmanlar (kalibrasyonda n < D) nicemlenir, geri kalan her şey tam duyarlık: etkiyi yalıtır
        ("S_RTN", lambda: nm.rtn_uygula_moe(taze(), konf, sadece_uzman=seyrek), ()),
        ("S_GPTQ_ROTA", lambda: nm.gptq_uygula_moe(taze(), kalib, konf, "rota", sadece_uzman=seyrek)[0], ("S_RTN",)),
        ("S_GPTQ_PAYLAS", lambda: nm.gptq_uygula_moe(taze(), kalib, konf, "paylas", lam=a.lam, zorla_n=a.zorla_n,
                                                      sadece_uzman=seyrek)[0], ("S_RTN", "S_GPTQ_ROTA")),
    ]
    modeller = {}
    for ad, kur, karsi in calis:
        t = time.time()
        mm = kur()
        olc_ve_kaydet(ad, mm, t, karsi)
        if ad in ("W3A8_H", "W3A8_H_GPTQ_ROTA", "W3A8_H_GPTQ_PAYLAS"):
            modeller[ad] = mm

    # --- 5. vekil ölçü: ayrık tokenlarda uzman başı göreli çıktı hatası (+ yalnız zorlanmış Hessian, lam taraması)
    ek = {"W3A8_H_GPTQ_ZORLA": lambda: nm.gptq_uygula_moe(taze(), kalib, konf, "zorla", zorla_n=a.zorla_n)[0]}
    for lam in (float(v) for v in a.lam_tara.split(",") if v):
        if lam != a.lam:
            ek[f"W3A8_H_GPTQ_PAYLAS_lam{lam:g}"] = (lambda lam=lam: nm.gptq_uygula_moe(taze(), kalib, konf, "paylas",
                                                                                     lam=lam, zorla_n=a.zorla_n)[0])
    for ad, kur in ek.items():
        modeller[ad] = kur()
    kova = {"n=0": lambda n: n == 0, "0<n<H": lambda n: 0 < n < H, "H<=n<D": lambda n: H <= n < D,
            "D<=n<4D": lambda n: D <= n < 4 * D, "n>=4D": lambda n: n >= 4 * D}
    for ad, mm in modeller.items():
        uh = nm.uzman_hata(moe, mm, x_d)
        satir = {}
        for kad, kosul in kova.items():
            hs, ns = [], []
            for bi, r in uh.items():
                for e, (hh, n_e) in enumerate(zip(r["hata"], r["n"])):
                    if kosul(int(say[bi][e])) and n_e > 0:
                        hs.append(hh); ns.append(n_e)
            satir[kad] = {"uzman": len(hs), "deger_token": int(sum(ns)),
                          "hata_ort": round(float(np.mean(hs)), 5) if hs else None,
                          "hata_tok_agirlikli": round(float(np.average(hs, weights=ns)), 5) if hs else None}
        hatalar[ad] = satir
        print(f"[uzman-hata] {ad} {json.dumps(satir)}", flush=True)
        (a.out / "uzman_hata.json").write_text(json.dumps(hatalar, indent=1))
    print("[moe] bitti", flush=True)


if __name__ == "__main__":
    main()
