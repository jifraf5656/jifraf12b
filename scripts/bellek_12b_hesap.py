"""12B (jifraf12b) eğitim belleği: kalem kalem, Kaggle TPU v5e-8 (8 çip x 16 GiB HBM) için.
Ölçüm değil hesaptır; TPU AOT derlemesi (MaxText train_compile.py) yapılmadı.
Kullanım: python scripts/bellek_12b_hesap.py [--json cikti.json]

Parametre sayımı jifraf12b() yapılandırmasından (meta aygıtta JifrafLM): toplam 12.134B.
MaxText ayar adları base.yml (HEAD a652251) ile aynıdır: weight_dtype, grad_dtype, mu_dtype,
param_update_stochastic_rounding, trainable_parameters_mask, num_vocab_tiling, remat_policy, scan_layers.
"""
from __future__ import annotations
import argparse, json

GiB = 2**30
CIP, HBM_CIP = 8, 16 * GiB          # v5e: çip başına 16 GiB
TOPLAM_HBM = CIP * HBM_CIP           # 128 GiB = 137.4 GB

D, L, L_DENSE, E, K, DE, DS, V96, VQW = 2560, 24, 4, 64, 4, 1104, 2208, 96_256, 151_936
L_MOE = L - L_DENSE
# meta aygıtta sayılan gruplar (milyar parametre)
GRUP = {"uzman": 10.8528e9, "dikkat": 0.3775e9, "dense_ffn": 0.3146e9, "ortak_uzman": 0.3391e9,
        "router": 0.0033e9, "gomme_96k_bagli": 0.2464e9}


def gruplar(sozluk: str) -> dict:
    g = dict(GRUP)
    if sozluk == "qwen_151k_bagsiz":   # faz2 koşucusu: Qwen sözlüğü, ayrı lm_head (logits_via_embedding=false)
        del g["gomme_96k_bagli"]
        g["gomme_qwen"] = VQW * D
        g["lm_head_qwen"] = VQW * D
    return g


# Muon: 2B matrisler (uzman, dikkat, ffn, router); Adam: gömme/lm_head/norm (nu ağırlık dtype'ını izler, optax sınırı)
ADAM = {"gomme_96k_bagli", "gomme_qwen", "lm_head_qwen"}
EGITILEN_B = {"dikkat", "ortak_uzman"}   # (b): yalnız dikkat + ortak uzman (Patron'un tanımı)

# senaryo: (ağırlık B, grad B, mu B, nu B, donuk ağırlık B, donuklar için grad var mı, eğitilen küme)
SENARYO = {
    "S0_maxtext_varsayilan": dict(w=4, g=4, mu=4, nu=4, w_donuk=4, donuk_grad=True, egit=None,
        ayar="weight_dtype=float32 grad_dtype=float32 mu_dtype=(boş->float32)"),
    "S1_faz2_bugun": dict(w=4, g=4, mu=2, nu=4, w_donuk=4, donuk_grad=True, egit=None,
        ayar="weight_dtype=float32 grad_dtype=float32 mu_dtype=bfloat16 (kaggle/jifraf2b_faz2.py)"),
    "S2_a_hepsi_bf16": dict(w=2, g=2, mu=2, nu=2, w_donuk=2, donuk_grad=True, egit=None,
        ayar="weight_dtype=bfloat16 grad_dtype=bfloat16 mu_dtype=bfloat16 param_update_stochastic_rounding=true"),
    "S3_b_maxtext_maske_oldugu_gibi": dict(w=4, g=4, mu=2, nu=4, w_donuk=4, donuk_grad=True, egit=EGITILEN_B,
        ayar="S1 + trainable_parameters_mask=[dikkat, ortak uzman] (gradyan yine hepsi için hesaplanır)"),
    "S4_b_yamali": dict(w=4, g=4, mu=2, nu=4, w_donuk=2, donuk_grad=False, egit=EGITILEN_B,
        ayar="S3 + yama: donuk uzmanlar bf16 tutulur, onlara stop_gradient (ağırlık gradyanı yok)"),
    "S5_a_arti_b": dict(w=2, g=2, mu=2, nu=2, w_donuk=2, donuk_grad=False, egit=EGITILEN_B,
        ayar="S2 + S4 birlikte"),
}


def durum_bellegi(s: dict, g: dict) -> dict:
    agirlik = grad = mu = nu = 0.0
    for ad, n in g.items():
        egitilir = s["egit"] is None or ad in s["egit"]
        agirlik += n * (s["w"] if egitilir else s["w_donuk"])
        if egitilir or s["donuk_grad"]:
            grad += n * s["g"]
        if egitilir:
            mu += n * s["mu"]
            if ad in ADAM:
                nu += n * s["nu"]
    return {"agirlik": agirlik, "grad": grad, "mu": mu, "nu": nu}


def gecici_cip(pdb: int, S: int, V: int, tiling: int, w_toplama_B: int) -> dict:
    """Çip başına geçici bellek tahmini (remat_policy=full, scan_layers=true, ici_fsdp=8)."""
    tok = pdb * S
    kalinti = L * tok * D * 2                              # katman girişleri, bf16, remat full
    logit = 2 * tok * V * 4 / tiling                       # fp32 logit + softmax gradyanı
    # FSDP: bir MoE katmanının tüm uzmanları her çipe toplanır (EP yoksa); bir katman + önden getirilen bir sonraki
    moe_katman = E * 3 * D * DE
    toplama = 2 * moe_katman * w_toplama_B
    moe_ara = tok * K * (2 * D + 3 * DE) * 2 * 2          # dağıtım/birleştirme + uzman ara etkinlikleri, ileri+geri
    return {"kalinti_etkinlik": kalinti, "logit": logit, "fsdp_uzman_toplama": toplama, "moe_ara": moe_ara}


def muon_ns_cip(uzman_egitilir: bool) -> tuple[float, float]:
    """Muon Newton-Schulz geçici belleği, çip başına (alt, üst). Uzmanlar istiflenmiş tek yaprak (20 katman x 64 uzman);
    bir yaprak için X + X^T X + bir ara kare. Alt: bir yaprak, bf16 (maxtext muon x.dtype'ta çalışır). Üst: üç yaprak
    (wi_0, wi_1, wo) aynı anda, fp32. Uzmanlar donuksa yalnız dikkat/ortak uzman matrisleri (en büyüğü ~ D x 2208)."""
    if uzman_egitilir:
        yaprak = L_MOE * E * (D * DE + 2 * DE * DE)
    else:
        yaprak = L_MOE * (D * DS + 2 * DS * DS)
    return yaprak * 2 / CIP, 3 * yaprak * 4 / CIP


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    cikti = {"toplam_hbm_GiB": TOPLAM_HBM / GiB, "toplam_hbm_GB": TOPLAM_HBM / 1e9, "sozluk": {}}
    for sozluk in ("96k_bagli", "qwen_151k_bagsiz"):
        g = gruplar(sozluk)
        P = sum(g.values())
        V = V96 if sozluk == "96k_bagli" else VQW
        print(f"\n=== sözlük {sozluk}: {P/1e9:.3f}B parametre ===")
        print(f"{'senaryo':34s} {'ağırlık':>8s} {'grad':>7s} {'mu':>6s} {'nu':>5s} {'durum GB':>9s} {'çip GiB':>8s}")
        cikti["sozluk"][sozluk] = {"parametre": P, "senaryo": {}}
        for ad, s in SENARYO.items():
            b = durum_bellegi(s, g)
            top = sum(b.values())
            print(f"{ad:34s} {b['agirlik']/1e9:8.1f} {b['grad']/1e9:7.1f} {b['mu']/1e9:6.1f} {b['nu']/1e9:5.1f}"
                  f" {top/1e9:9.1f} {top/CIP/GiB:8.2f}")
            ns_alt, ns_ust = muon_ns_cip(s["egit"] is None)
            gec = sum(gecici_cip(1, 2048, V, 1, 2).values())
            cip_alt, cip_ust = top / CIP / GiB + (gec + ns_alt) / GiB, top / CIP / GiB + (gec + ns_ust) / GiB
            print(f"{'':34s}   + geçici (pdb1 S2048, tiling1) {gec/GiB:.2f} + Muon NS {ns_alt/GiB:.2f}..{ns_ust/GiB:.2f}"
                  f" -> çip başına {cip_alt:.1f}..{cip_ust:.1f} GiB / 16")
            cikti["sozluk"][sozluk]["senaryo"][ad] = {**{k: v / 1e9 for k, v in b.items()}, "toplam_GB": top / 1e9,
                                                      "cip_GiB": top / CIP / GiB, "ayar": s["ayar"],
                                                      "muon_ns_GiB": [ns_alt / GiB, ns_ust / GiB],
                                                      "cip_toplam_GiB_pdb1": [cip_alt, cip_ust]}
        print("geçici (çip başına, GiB):")
        cikti["sozluk"][sozluk]["gecici"] = {}
        for pdb, tiling, wB in ((1, 1, 2), (2, 1, 2), (4, 1, 2), (4, 4, 2), (1, 1, 4)):
            t = gecici_cip(pdb, 2048, V, tiling, wB)
            anahtar = f"pdb{pdb}_S2048_tiling{tiling}_toplama{wB}B"
            print(f"  {anahtar:32s} " + " ".join(f"{k}={v/GiB:.2f}" for k, v in t.items())
                  + f" | toplam {sum(t.values())/GiB:.2f}")
            cikti["sozluk"][sozluk]["gecici"][anahtar] = {k: v / GiB for k, v in t.items()}
    if a.json:
        with open(a.json, "w") as f:
            json.dump(cikti, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
