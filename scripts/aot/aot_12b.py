"""JIFRAF-12B'yi MaxText train_compile.py ile Kaggle TPU v5e-8 topolojisine CPU'da AOT derler, çip başı bellek dökümünü
derleyicinin kendi bellek analizinden (compiled.memory_analysis()) okur ve JSON'a yazar.

Gerekenler: MaxText a652251 (param_update_stochastic_rounding bu sürümde var; faz 2'nin sabitlediği 4b5b24c'de yok)
+ scripts/aot/maxtext_deepseek_gqa.patch, jax[tpu] (libtpu). TPU gerekmez: derleyici hedef topolojiyi libtpu'dan alır.

Kullanım:
  python scripts/aot/aot_12b.py --maxtext /yol/maxtext --py /yol/venv/bin/python --ad taban            # temel ayar
  python scripts/aot/aot_12b.py ... --ad pdb2 per_device_batch_size=2                                  # ek ayar ezme
  python scripts/aot/aot_12b.py ... --kucuk --ad duman                                                 # küçük model, hızlı deneme

Mimari eşleme (jifraf12b() + Qwen sözlüğü): MaxText'te GQA + ilk 4 katman dense + ortak uzman + sigmoid router + denge
bias'ını aynı anda veren hazır blok yok. decoder_block=deepseek dense/MoE ayrımını, ortak uzmanı ve sigmoid + bias
yönlendirmeyi (JIFRAF ile aynı kural) verir; yamayla attention_type=global olunca MLA yerine GQA + QK-norm kullanılır.
Ortak uzman 2208 = shared_experts=2 x moe_mlp_dim 1104: tek SwiGLU bloğu, ara boyut 2208 (JIFRAF ile aynı).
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

MIMARI_12B = [
    "decoder_block=deepseek", "attention_type=global", "use_qk_norm=true", "rope_max_timescale=500000",
    "base_emb_dim=2560", "base_num_query_heads=20", "base_num_kv_heads=4", "head_dim=128",
    "base_num_decoder_layers=24", "first_num_dense_layers=4", "base_mlp_dim=10240",
    "num_experts=64", "num_experts_per_tok=4", "base_moe_mlp_dim=1104", "shared_experts=2",
    "routed_score_func=sigmoid", "routed_bias=true", "norm_topk_prob=true",
    "vocab_size=151936", "logits_via_embedding=false",
    "megablox=true", "sparse_matmul=true", "capacity_factor=-1.0", "load_balance_loss_weight=0.001",
]
# Küçük duman testi: aynı yol, küçük boyutlar (dakikalar değil saniyeler).
MIMARI_KUCUK = [
    "decoder_block=deepseek", "attention_type=global", "use_qk_norm=true",
    "base_emb_dim=256", "base_num_query_heads=4", "base_num_kv_heads=2", "head_dim=64",
    "base_num_decoder_layers=4", "first_num_dense_layers=1", "base_mlp_dim=1024",
    "num_experts=8", "num_experts_per_tok=2", "base_moe_mlp_dim=128", "shared_experts=2",
    "routed_score_func=sigmoid", "routed_bias=true", "norm_topk_prob=true",
    "vocab_size=4096", "logits_via_embedding=false",
    "megablox=true", "sparse_matmul=true", "capacity_factor=-1.0",
]
# Patron'un istediği eğitim ayarları (15 Ara).
EGITIM = [
    "weight_dtype=bfloat16", "grad_dtype=bfloat16", "mu_dtype=bfloat16", "param_update_stochastic_rounding=true",
    "opt_type=muon", "muon_consistent_rms=0.2", "muon_weight_decay=0.1", "adam_b2=0.95",
    "ici_fsdp_parallelism=8", "remat_policy=full", "num_vocab_tiling=4", "scan_layers=true",
    "per_device_batch_size=1", "max_target_length=2048", "dtype=bfloat16",
]
TOPOLOJI = ["compile_topology=v5e-8", "compile_topology_num_slices=1", "skip_jax_distributed_system=True"]

ALAN = ["generated_code_size_in_bytes", "argument_size_in_bytes", "output_size_in_bytes", "alias_size_in_bytes",
        "temp_size_in_bytes", "host_temp_size_in_bytes"]


def coz(cikti: str) -> dict:
    m = re.search(r"CompiledMemoryStats\(([^)]*)\)", cikti)
    if not m:
        return {}
    d = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", m.group(1))}
    r = {k: d.get(k, 0) for k in ALAN}
    # Çip başı yerleşik bellek: argüman + çıktı - takma ad (bağışlanan durum iki kez sayılmasın) + geçici + kod.
    yer = r["argument_size_in_bytes"] + r["output_size_in_bytes"] - r["alias_size_in_bytes"] + r["temp_size_in_bytes"]
    r["yerlesik_bayt"] = yer
    r["kod_dahil_bayt"] = yer + r["generated_code_size_in_bytes"]
    r["GiB"] = {k.replace("_size_in_bytes", ""): round(v / GiB, 3) for k, v in r.items() if k.endswith("bayt") or k.endswith("_bytes")}
    pm = re.search(r"Peak memory: ([\d.]+) GiB", cikti)
    if pm:
        r["maxtext_peak_GiB"] = float(pm.group(1))
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--maxtext", required=True)
    ap.add_argument("--py", default=sys.executable)
    ap.add_argument("--ad", required=True)
    ap.add_argument("--cikti", default="raporlar/aot_12b")
    ap.add_argument("--kucuk", action="store_true")
    ap.add_argument("ezme", nargs="*", help="ek MaxText ayarları (anahtar=değer); öncekileri ezer")
    a = ap.parse_args()

    ayar = (MIMARI_KUCUK if a.kucuk else MIMARI_12B) + EGITIM + TOPOLOJI + [f"run_name=aot_{a.ad}",
                                                                         "base_output_directory=/tmp/aot_out"]
    son = {}
    for kv in ayar + a.ezme:
        son[kv.split("=", 1)[0]] = kv
    args = list(son.values())
    cmd = [a.py, "-m", "maxtext.trainers.pre_train.train_compile",
           os.path.join(a.maxtext, "src/maxtext/configs/base.yml"), *args]
    os.makedirs(a.cikti, exist_ok=True)
    t = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, cwd="/tmp")
    sure = time.time() - t
    log = p.stdout + p.stderr
    with open(os.path.join(a.cikti, f"{a.ad}.log"), "w") as f:
        f.write("\n".join(l for l in log.splitlines() if "Config param" not in l))
    bellek = coz(log)
    hata = None
    if p.returncode != 0 or not bellek:
        hata = "\n".join(l for l in log.splitlines()[-40:])
    oom = bool(re.search(r"RESOURCE_EXHAUSTED|Ran out of memory|exceeds the memory|out of memory", log, re.I))
    kayit = {"ad": a.ad, "kucuk": a.kucuk, "donus": p.returncode, "derleme_sn": round(sure, 1), "oom_mesaji": oom,
             "ayarlar": args, "bellek": bellek, "hbm_cip_GiB": 16.0, "hata_kuyrugu": hata}
    if bellek:
        kayit["sigar_mi"] = bellek["yerlesik_bayt"] <= 16 * GiB
    with open(os.path.join(a.cikti, f"{a.ad}.json"), "w") as f:
        json.dump(kayit, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: kayit[k] for k in ("ad", "donus", "derleme_sn", "oom_mesaji")}, ensure_ascii=False))
    print(json.dumps(bellek.get("GiB", {}), ensure_ascii=False))
    if hata:
        print(hata)


if __name__ == "__main__":
    main()
