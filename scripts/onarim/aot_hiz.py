"""12B eğitiminin Kaggle TPU v5e-8'deki token hızını MaxText ile hesaplar (16 Ara 2026).

Yöntem (TPU yok, CPU'da):
  1) Her yapılandırma MaxText train_compile.py ile v5e-8 topolojisine AOT derlenir: sığıyor mu, çip başı tepe bellek.
  2) Adım başına model FLOP'u MaxText'in kendi formülüyle (maxtext_utils.calculate_tflops_training_per_device) alınır.
     Derleyicinin cost_analysis'i megablox (Pallas) çekirdeklerini saymadığı için kullanılmaz (düşük çıkıyor).
  3) MFU, aynı makinede ölçülmüş tek gerçek koşudan (faz 2, 2B MoE, v9/v10: 4,13 sn/adım, 262.144 token/adım)
     aynı formülle geri hesaplanır ve 12B'ye uygulanır. Ayrıca %10-%30 aralığı verilir.

Kullanım:
  python scripts/onarim/aot_hiz.py --maxtext /yol/maxtext --py /yol/venv/bin/python --cikti raporlar/onarim/aot
  python scripts/onarim/aot_hiz.py ... --yalniz q48_pdb4            # tek yapılandırma
JIFRAF-12B (j12_*) satırları scripts/aot/maxtext_deepseek_gqa.patch'in MaxText'e uygulanmış olmasını ister.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time

GiB = 2**30
V5E_TFLOPS = 197.0          # bf16 tepe, çip başı
FAZ2_OLCUM = {"sn_adim": 4.13, "token_adim": 262144}   # faz 2 v9/v10 koşu kayıtları (16 Ara raporu)

TOPOLOJI = ["compile_topology=v5e-8", "compile_topology_num_slices=1", "skip_jax_distributed_system=True",
            "base_output_directory=/tmp/aot_out"]
# Budanmış Qwen3-30B-A3B-Base: 48 uzman/katman (REAP), geri kalan her şey Qwen3-30B-A3B ile aynı.
Q48 = ["model_name=qwen3-30b-a3b-base", "override_model_config=True", "num_experts=48", "logits_via_embedding=false",
       "megablox=true", "sparse_matmul=true", "capacity_factor=-1.0", "load_balance_loss_weight=0.001"]
# 15 Ara AOT işinde v5e-8'e sığdığı gösterilen eğitim ayarları (raporlar/bellek_12b.md bölüm 4).
EGITIM_12B = ["weight_dtype=bfloat16", "grad_dtype=bfloat16", "mu_dtype=bfloat16", "param_update_stochastic_rounding=true",
              "opt_type=muon", "muon_type=maxtext_muon", "muon_use_all_to_all=true", "muon_consistent_rms=0.2",
              "muon_weight_decay=0.1", "adam_b2=0.95", "ici_fsdp_parallelism=8", "remat_policy=full",
              "num_vocab_tiling=4", "scan_layers=true", "max_target_length=2048", "dtype=bfloat16"]
# Faz 2 koşucusunun ayarları (kaggle/jifraf2b_faz2.py): qwen3-0.6b gövde + 64x384 top-8, 64K sözlük, pdb 16.
FAZ2 = ["model_name=qwen3-0.6b", "override_model_config=True", "vocab_size=64000", "logits_via_embedding=false",
        "decoder_block=qwen3_moe", "num_experts=64", "num_experts_per_tok=8", "norm_topk_prob=true", "routed_bias=true",
        "base_moe_mlp_dim=384", "megablox=true", "sparse_matmul=true", "capacity_factor=-1.0",
        "load_balance_loss_weight=0.01", "opt_type=muon", "muon_consistent_rms=0.2", "muon_weight_decay=0.1",
        "adam_b2=0.95", "mu_dtype=bfloat16", "remat_policy=full", "scan_layers=true", "per_device_batch_size=16",
        "max_target_length=2048", "dtype=bfloat16"]
# JIFRAF-12B (2B'den büyütme yolunun hedefi): 15 Ara AOT ile aynı eşleme (deepseek bloğu + GQA yaması).
J12 = ["decoder_block=deepseek", "attention_type=global", "use_qk_norm=true", "rope_max_timescale=500000",
       "base_emb_dim=2560", "base_num_query_heads=20", "base_num_kv_heads=4", "head_dim=128",
       "base_num_decoder_layers=24", "first_num_dense_layers=4", "base_mlp_dim=10240",
       "num_experts=64", "num_experts_per_tok=4", "base_moe_mlp_dim=1104", "shared_experts=2",
       "routed_score_func=sigmoid", "routed_bias=true", "norm_topk_prob=true",
       "vocab_size=151936", "logits_via_embedding=false",
       "megablox=true", "sparse_matmul=true", "capacity_factor=-1.0", "load_balance_loss_weight=0.001"]

YAPILAR = {
    "faz2_pdb16": FAZ2,
    "q48_pdb1": Q48 + EGITIM_12B + ["per_device_batch_size=1"],
    "q48_pdb2": Q48 + EGITIM_12B + ["per_device_batch_size=2"],
    "q48_pdb4": Q48 + EGITIM_12B + ["per_device_batch_size=4"],
    "q48_pdb8": Q48 + EGITIM_12B + ["per_device_batch_size=8"],
    # Qwen AdamW ile ön eğitildi; AdamW (mu+nu bf16) sığıyor mu?
    "q48_adamw_pdb1": Q48 + [x for x in EGITIM_12B if not x.startswith(("opt_type", "muon_"))]
                      + ["opt_type=adamw", "per_device_batch_size=1"],
    "q48_adamw_pdb4": Q48 + [x for x in EGITIM_12B if not x.startswith(("opt_type", "muon_"))]
                      + ["opt_type=adamw", "per_device_batch_size=4"],
    "j12_pdb4": J12 + EGITIM_12B + ["per_device_batch_size=4"],
}

TFLOPS_KOD = r"""
import json, sys
from maxtext.configs import pyconfig
from maxtext.utils import maxtext_utils
c = pyconfig.initialize(sys.argv[1:])
top, w, a = maxtext_utils.calculate_tflops_training_per_device(c, log=False)
print("JIFRAF_TFLOPS", json.dumps({"toplam": top, "agirlik": w, "dikkat": a,
      "token_cip_adim": c.per_device_batch_size * c.max_target_length}))
"""


def ayar_birlestir(liste):
    son = {}
    for kv in liste:
        son[kv.split("=", 1)[0]] = kv
    return list(son.values())


def tflops(py, mt, args):
    p = subprocess.run([py, "-c", TFLOPS_KOD, os.path.join(mt, "src/maxtext/configs/base.yml"), *args],
                       capture_output=True, text=True, cwd="/tmp")
    m = re.search(r"JIFRAF_TFLOPS (\{.*\})", p.stdout)
    if not m:
        raise RuntimeError(p.stdout[-2000:] + p.stderr[-3000:])
    return json.loads(m.group(1))


def derle(py, mt, args):
    t = time.time()
    p = subprocess.run([py, "-m", "maxtext.trainers.pre_train.train_compile",
                        os.path.join(mt, "src/maxtext/configs/base.yml"), *args],
                       capture_output=True, text=True, cwd="/tmp")
    log = p.stdout + p.stderr
    r = {"donus": p.returncode, "sn": round(time.time() - t, 1)}
    m = re.search(r"CompiledMemoryStats\(([^)]*)\)", log)
    if m:
        d = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", m.group(1))}
        yer = d["argument_size_in_bytes"] + d["output_size_in_bytes"] - d["alias_size_in_bytes"] + d["temp_size_in_bytes"]
        r.update(arguman_GiB=round(d["argument_size_in_bytes"] / GiB, 2), gecici_GiB=round(d["temp_size_in_bytes"] / GiB, 2),
                 yerlesik_GiB=round(yer / GiB, 2))
    m = re.search(r"exceeds available HBM \(([\d.]+)G\)", log)
    h = re.search(r"HLO temporaries \(([\d.]+)G\)", log)
    if h:
        r["asim_GiB"] = float(h.group(1))
    r["sigiyor"] = bool(m is None and p.returncode == 0 and "yerlesik_GiB" in r)
    if p.returncode != 0 and not h:
        r["hata"] = "\n".join(l for l in log.splitlines()[-25:] if "Config param" not in l)
    return r, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maxtext", required=True)
    ap.add_argument("--py", default=sys.executable)
    ap.add_argument("--cikti", default="raporlar/onarim/aot")
    ap.add_argument("--yalniz", nargs="*")
    a = ap.parse_args()
    os.makedirs(a.cikti, exist_ok=True)
    sonuc_yol = os.path.join(a.cikti, "hiz.json")
    sonuc = json.load(open(sonuc_yol)) if os.path.exists(sonuc_yol) else {}
    for ad, ayar in YAPILAR.items():
        if a.yalniz and ad not in a.yalniz:
            continue
        args = ayar_birlestir(ayar + TOPOLOJI + [f"run_name=aot_{ad}"])
        tf = tflops(a.py, a.maxtext, [x for x in args if not x.startswith("compile_topology")])
        r, log = derle(a.py, a.maxtext, args)
        with open(os.path.join(a.cikti, f"{ad}.log"), "w") as f:
            f.write("\n".join(l for l in log.splitlines() if "Config param" not in l))
        sonuc[ad] = {"ayarlar": args, "tflops_cip_adim": tf, "bellek": r}
        print(ad, json.dumps({"tflops": round(tf["toplam"], 2), **{k: v for k, v in r.items() if k != "hata"}}), flush=True)
        if "hata" in r:
            print(r["hata"])
        json.dump(sonuc, open(sonuc_yol, "w"), indent=1, ensure_ascii=False)

    # MFU kalibrasyonu: faz 2 ölçümü
    if "faz2_pdb16" in sonuc:
        f = sonuc["faz2_pdb16"]["tflops_cip_adim"]
        mfu = f["toplam"] / FAZ2_OLCUM["sn_adim"] / V5E_TFLOPS
        sonuc["kalibrasyon"] = {"faz2_olcum": FAZ2_OLCUM, "faz2_tflops_cip_adim": round(f["toplam"], 3),
                                "faz2_mfu": round(mfu, 4)}
        for ad, s in sonuc.items():
            if ad == "kalibrasyon" or "tflops_cip_adim" not in s:
                continue
            t = s["tflops_cip_adim"]
            # token/sn (8 çip) = 8 * token_cip_adim / (TFLOP_adim / (MFU * 197))
            tps = lambda m: 8 * t["token_cip_adim"] * m * V5E_TFLOPS / t["toplam"]
            s["tok_sn"] = {"faz2_mfu": round(tps(mfu)), "mfu_10": round(tps(0.10)), "mfu_20": round(tps(0.20)),
                           "mfu_30": round(tps(0.30))}
            s["tflop_token"] = round(t["toplam"] / t["token_cip_adim"] * 1e12, -6)
        json.dump(sonuc, open(sonuc_yol, "w"), indent=1, ensure_ascii=False)
        print(json.dumps({k: (v.get("tok_sn"), v.get("bellek", {}).get("yerlesik_GiB")) for k, v in sonuc.items()
                          if k != "kalibrasyon"}, ensure_ascii=False))
        print(json.dumps(sonuc["kalibrasyon"]))


if __name__ == "__main__":
    main()
