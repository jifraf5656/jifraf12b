"""Onarım eğrisinden 0,80 TR bpb'ye inmek için gereken token tahmini.

Girdi: maxtext_eval_yama.py'nin yazdığı JSONL ({"token", "bpb", ...}; token=0 noktası budanmış başlangıç).
Model: bpb(T) = c + a * (T + T0)^(-b)   (taban c, ölçek a, üs b, kaydırma T0; T milyon token)
Uydurma: b ve T0 ızgarası, her ızgara noktasında c ve a doğrusal en küçük kareler (scipy gerekmez).
Belirsizlik: noktaların alt kümeleriyle (ilk %25'i atarak, son nokta(lar)ı atarak, yalnız sabit-lr evresi) yeniden uydurma
ve en iyi uyumun yakınındaki (SSE <= 1.5 x en iyi) ızgara noktaları -> hedefe token aralığı.
Uyarı: eğri tek bir öğrenme oranı/zamanlama için geçerli. lr azaltma evresindeki noktalar (--sabit-bitis) eğriyi
olduğundan dik gösterir; varsayılan olarak tahmin yalnız sabit-lr noktalarıyla yapılır, azaltma evresi ayrıca raporlanır.

  python egri_tahmin.py --jsonl run_A.jsonl [--jsonl run_B.jsonl] --hedef 0.80 --sabit-bitis 40 --out egri.json --cizim egri.png
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def oku(p) -> tuple[np.ndarray, np.ndarray]:
    sat = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    d = {}
    for s in sat:                       # aynı adımda tekrar ölçüm varsa sonuncusu
        d[int(s["token"])] = float(s["bpb"])
    k = sorted(d)
    return np.array(k, dtype=float) / 1e6, np.array([d[x] for x in k])


def uydur(T, y, bler=None, t0ler=None):
    """Döner: (sse, c, a, b, T0) listesi (sse'ye göre sıralı)."""
    bler = np.linspace(0.05, 2.0, 79) if bler is None else bler
    t0ler = np.concatenate([[0.05, 0.1, 0.25, 0.5], np.geomspace(1, 200, 24)]) if t0ler is None else t0ler
    out = []
    for b in bler:
        for t0 in t0ler:
            x = (T + t0) ** (-b)
            A = np.stack([np.ones_like(x), x], 1)
            (c, a), *_ = np.linalg.lstsq(A, y, rcond=None)
            if c < 0:  # bpb tabanı negatif olamaz: c=0 ile yeniden uydur
                c, a = 0.0, float(x @ y / (x @ x))
            if a <= 0:
                continue
            sse = float(((A @ np.array([c, a]) - y) ** 2).sum())
            out.append((sse, float(c), float(a), float(b), float(t0)))
    out.sort()
    return out


def hedefe(c, a, b, t0, hedef):
    if c >= hedef:
        return math.inf
    return max(0.0, ((hedef - c) / a) ** (-1 / b) - t0)


def tahmin(T, y, hedef):
    fits = uydur(T, y)
    en = fits[0]
    yakin = [f for f in fits if f[0] <= max(1.5 * en[0], en[0] + 1e-10)]
    ts = [hedefe(*f[1:], hedef) for f in yakin]
    sonlu = [t for t in ts if math.isfinite(t)]
    return {"nokta": len(T), "en_iyi": dict(zip(("sse", "c", "a", "b", "T0"), en)),
            "hedef_mtok": hedefe(*en[1:], hedef),
            "aralik_mtok": [min(sonlu) if sonlu else math.inf, max(ts) if ts else math.inf],
            "taban_araligi": [min(f[1] for f in yakin), max(f[1] for f in yakin)],
            "ulasamayan_uyum_orani": round(1 - len(sonlu) / max(1, len(ts)), 3)}


def gozlenen(T, y, hedef):
    """Hedef eğri içinde geçildiyse doğrusal aradeğerleme ile ilk geçiş noktası."""
    for i in range(1, len(T)):
        if y[i] <= hedef < y[i - 1]:
            return float(T[i - 1] + (y[i - 1] - hedef) / (y[i - 1] - y[i]) * (T[i] - T[i - 1]))
    return None


def analiz(T, y, hedef, sabit_bitis=None) -> dict:
    s = {"baslangic_bpb": float(y[0]), "son_bpb": float(y[-1]), "son_mtok": float(T[-1]),
         "gozlenen_hedef_mtok": gozlenen(T, y, hedef)}
    m = T <= sabit_bitis + 1e-9 if sabit_bitis else np.ones_like(T, dtype=bool)
    Ts, ys = T[m], y[m]
    alt = {"tum_sabit": (Ts, ys)}
    if len(Ts) >= 6:
        k = max(1, len(Ts) // 4)
        alt["ilk_ceyrek_atilmis"] = (Ts[k:], ys[k:])
        alt["son_iki_atilmis"] = (Ts[:-2], ys[:-2])
        alt["yalniz_ikinci_yari"] = (Ts[len(Ts) // 2:], ys[len(Ts) // 2:])
    s["uyumlar"] = {ad: tahmin(t, v, hedef) for ad, (t, v) in alt.items() if len(t) >= 4}
    hs = [u["hedef_mtok"] for u in s["uyumlar"].values()]
    ar = [x for u in s["uyumlar"].values() for x in u["aralik_mtok"]]
    s["ozet"] = {"hedef": hedef, "merkez_mtok": float(np.median(hs)) if hs else None,
                 "alt_mtok": min(ar) if ar else None, "ust_mtok": max(ar) if ar else None}
    if sabit_bitis and (~m).any():
        s["azaltma_evresi"] = {"bpb_dusus": float(y[m][-1] - y[-1]), "mtok": float(T[-1] - Ts[-1])}
    return s


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", action="append", required=True)
    ap.add_argument("--etiket", action="append", default=None)
    ap.add_argument("--hedef", type=float, default=0.80)
    ap.add_argument("--sabit-bitis", type=float, default=None, help="lr azaltmanın başladığı token (milyon)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--cizim", default=None)
    a = ap.parse_args(argv)
    etiket = a.etiket or [Path(p).stem for p in a.jsonl]
    sonuc = {}
    for p, e in zip(a.jsonl, etiket):
        T, y = oku(p)
        sonuc[e] = analiz(T, y, a.hedef, a.sabit_bitis)
        o = sonuc[e]["ozet"]
        print(f"{e}: {y[0]:.3f} -> {y[-1]:.3f} bpb ({T[-1]:.1f}M tok); {a.hedef} için ~{o['merkez_mtok']:.0f}M tok "
              f"(aralık {o['alt_mtok']:.0f}-{o['ust_mtok']:.0f}M)", flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(sonuc, indent=1, default=lambda x: None if not math.isfinite(x) else x))
    if a.cizim:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.2))
        for p, e in zip(a.jsonl, etiket):
            T, y = oku(p)
            ax.plot(T, y, "o", ms=4, label=e)
            u = sonuc[e]["uyumlar"]["tum_sabit"]["en_iyi"]
            ust = sonuc[e]["ozet"]["merkez_mtok"]
            xs = np.linspace(0, max(T[-1], min(ust if ust and math.isfinite(ust) else T[-1], 50 * T[-1])) * 1.1, 300)
            ax.plot(xs, u["c"] + u["a"] * (xs + u["T0"]) ** (-u["b"]), "-", lw=1)
        ax.axhline(a.hedef, color="gray", ls="--", lw=1)
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xlabel("onarım tokenı (milyon)")
        ax.set_ylabel("TR bpb")
        ax.legend()
        fig.tight_layout()
        fig.savefig(a.cizim, dpi=130)


if __name__ == "__main__":
    main()
