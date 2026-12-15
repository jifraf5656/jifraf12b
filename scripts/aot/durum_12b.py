"""AOT derlemesine giren eğitim durumunun (ağırlık + Muon/Adam durumu) yaprak yaprak dökümü: şekil, dtype, çip başı bayt.
Derleme yapmaz; train_compile.get_shaped_inputs ile soyut durumu kurar. Parametre sayısını jifraf12b() ile karşılaştırmak
ve bf16 ayarlarının gerçekten uygulandığını görmek için.

Kullanım: python scripts/aot/durum_12b.py --maxtext /yol/maxtext --cikti raporlar/aot_12b/durum_taban.json [ezme ...]
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aot_12b import EGITIM, MIMARI_12B, MIMARI_KUCUK, TOPOLOJI  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--maxtext", required=True)
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--kucuk", action="store_true")
    ap.add_argument("ezme", nargs="*")
    a = ap.parse_args()
    son = {}
    for kv in (MIMARI_KUCUK if a.kucuk else MIMARI_12B) + EGITIM + TOPOLOJI + ["run_name=durum", "base_output_directory=/tmp/aot_out"] + a.ezme:
        son[kv.split("=", 1)[0]] = kv
    argv = ["x", os.path.join(a.maxtext, "src/maxtext/configs/base.yml"), *son.values()]

    import jax
    import numpy as np
    from maxtext.configs import pyconfig
    from maxtext.trainers.pre_train import train_compile as tc

    cfg = pyconfig.initialize(argv)
    mesh = tc.get_topology_mesh(cfg)
    args, _, shard, _, _ = tc.get_shaped_inputs(mesh, cfg)
    durum = args[0]
    yapraklar = jax.tree_util.tree_flatten_with_path(durum)[0]
    sh = jax.tree_util.tree_leaves(shard)
    satir, grup = [], collections.defaultdict(lambda: [0, 0])
    for (yol, x), s in zip(yapraklar, sh):
        if not hasattr(x, "shape") or "key<" in str(x.dtype):
            continue
        ad = jax.tree_util.keystr(yol)
        n = int(np.prod(x.shape)) if x.shape else 1
        bayt = n * np.dtype(x.dtype).itemsize
        try:
            cip = int(np.prod(s.shard_shape(x.shape))) * np.dtype(x.dtype).itemsize
        except Exception:  # noqa: BLE001
            cip = bayt
        tur = ("opt_state" if "opt_state" in ad else "model") + ":" + str(x.dtype)
        grup[tur][0] += n
        grup[tur][1] += cip
        satir.append({"yol": ad, "sekil": list(x.shape), "dtype": str(x.dtype), "n": n, "cip_bayt": cip})
    model_n = sum(r["n"] for r in satir if "opt_state" not in r["yol"] and r["dtype"] in ("bfloat16", "float32"))
    ozet = {"model_parametre": model_n,
            "grup": {k: {"eleman": v[0], "cip_GiB": round(v[1] / 2**30, 3)} for k, v in sorted(grup.items())},
            "toplam_durum_cip_GiB": round(sum(v[1] for v in grup.values()) / 2**30, 3)}
    os.makedirs(os.path.dirname(a.cikti) or ".", exist_ok=True)
    with open(a.cikti, "w") as f:
        json.dump({"ozet": ozet, "yapraklar": satir}, f, indent=1, ensure_ascii=False)
    print(json.dumps(ozet, indent=1, ensure_ascii=False))
    for r in satir:
        if "opt_state" not in r["yol"]:
            print(r["yol"], r["sekil"], r["dtype"])


if __name__ == "__main__":
    main()
