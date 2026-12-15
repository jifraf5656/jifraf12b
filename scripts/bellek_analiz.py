"""bellek_kucuk.py sonuçlarını özetler: rejim başına son değer bpb (tohum ortalaması), kararlılık sayaçları,
ref'e göre eşli bootstrap (pencere başına bpb, iki tohumun ortalaması). Çizim: --png verilirse kayıp eğrileri.
Kullanım: python scripts/bellek_analiz.py KOS_KLASORU [--json ozet.json] [--png egri.png]"""
from __future__ import annotations
import argparse, glob, json
from pathlib import Path
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kos", type=Path)
    ap.add_argument("--json", default=None)
    ap.add_argument("--png", default=None)
    a = ap.parse_args()
    kayit, pencere = [], {}
    for f in sorted(glob.glob(str(a.kos / "sonuc_*.json"))):
        kayit += json.load(open(f))["evre1"]
    for f in sorted(glob.glob(str(a.kos / "pencere_*.json"))):
        pencere |= json.load(open(f))
    rejimler = sorted({r["rejim"] for r in kayit}, key=["ref", "a_yakin", "a_sr", "b"].index)
    ozet = {}
    print(f"{'rejim':8s} {'son bpb':>9s} {'fark':>7s} {'%95 GA':>17s} {'sıçr':>5s} {'NaN':>4s} {'kayıp':>6s}"
          f" {'göreli':>8s} {'ölü':>4s} {'maks/ort':>8s} {'eğitilen':>9s}")
    ref = np.mean([pencere[k] for k in pencere if k.startswith("ref/")], axis=0)
    rng = np.random.default_rng(0)
    for rj in rejimler:
        rs = [r for r in kayit if r["rejim"] == rj]
        son = [r["eval"][-1][1] for r in rs]
        p = np.mean([pencere[k] for k in pencere if k.startswith(rj + "/")], axis=0)
        fark = p - ref
        bs = [fark[rng.integers(0, len(fark), len(fark))].mean() for _ in range(5000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        oz = {"son_bpb": son, "son_bpb_ort": float(np.mean(son)), "fark_ref": float(fark.mean()),
              "ga95": [float(lo), float(hi)], "sicrama": [r["sicrama"] for r in rs], "nan": [r["nan"] for r in rs],
              "yuvarlamada_kaybolan": [r.get("yuvarlamada_kaybolan") for r in rs],
              "goreli_adim": [r.get("goreli_adim") for r in rs], "router": [r.get("router") for r in rs],
              "egitilen_param": rs[0]["egitilen_param"], "maks_gn": [max(x[2] for x in r["adim"]) for r in rs],
              "agirlik_rms_son": [r.get("agirlik_rms_son") for r in rs],
              "eval": [r["eval"] for r in rs]}
        ozet[rj] = oz
        kay = np.nanmean([x for x in oz["yuvarlamada_kaybolan"] if x is not None] or [np.nan])
        gor = np.nanmean([x for x in oz["goreli_adim"] if x is not None] or [np.nan])
        olu = np.mean([r["olu_uzman"] for r in oz["router"] if r]) if any(oz["router"]) else float("nan")
        mo = np.mean([r["max_ort_en_kotu"] for r in oz["router"] if r]) if any(oz["router"]) else float("nan")
        print(f"{rj:8s} {oz['son_bpb_ort']:9.4f} {oz['fark_ref']:+7.4f} [{lo:+.4f},{hi:+.4f}] {sum(oz['sicrama']):5d}"
              f" {sum(oz['nan']):4d} {kay:6.3f} {gor:8.2e} {olu:4.1f} {mo:8.2f} {oz['egitilen_param']/1e6:8.2f}M")
    if a.json:
        json.dump(ozet, open(a.json, "w"), ensure_ascii=False, indent=1)
    if a.png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for i, rj in enumerate(rejimler):
            for j, ev in enumerate(ozet[rj]["eval"]):
                x, y = zip(*ev)
                ax[0].plot(x, y, color=f"C{i}", ls="-" if j == 0 else "--", label=rj if j == 0 else None)
            for r in [r for r in kayit if r["rejim"] == rj][:1]:
                s = np.array([x[0] for x in r["adim"]]); l = np.array([x[1] for x in r["adim"]])
                k = 10
                ax[1].plot(s[k - 1:], np.convolve(l, np.ones(k) / k, "valid"), color=f"C{i}", label=rj)
        ax[0].set_title("değer bpb (düz: tohum 0, kesik: tohum 1)"); ax[0].set_xlabel("adım"); ax[0].legend()
        ax[1].set_title("eğitim bpb (tohum 0, 10'luk ortalama)"); ax[1].set_xlabel("adım"); ax[1].legend()
        fig.tight_layout(); fig.savefig(a.png, dpi=110)


if __name__ == "__main__":
    main()
