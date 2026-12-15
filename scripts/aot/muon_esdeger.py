"""optax_muon ile maxtext_muon (+ all-to-all) aynı güncellemeyi mi yapıyor? Küçük JIFRAF-12B ikizini (aynı deepseek+GQA
yolu) CPU'da 8 sahte aygıtta, ici_fsdp_parallelism=8 ile birkaç adım eğitir ve kayıpları karşılaştırır. fp32 ağırlık
kullanılır ki fark yalnız optimizerdan gelsin. Ayrıca gerçek bir ileri/geri geçişle GQA yamasını da sınar.

Kullanım: python scripts/aot/muon_esdeger.py --maxtext /yol/maxtext --py /yol/venv/bin/python
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aot_12b import MIMARI_KUCUK  # noqa: E402

ORTAK = ["opt_type=muon", "muon_consistent_rms=0.2", "muon_weight_decay=0.1", "adam_b2=0.95",
         "ici_fsdp_parallelism=8", "remat_policy=full", "num_vocab_tiling=4", "scan_layers=true",
         "per_device_batch_size=1", "max_target_length=128", "dataset_type=synthetic", "steps=8",
         "learning_rate=3e-3", "warmup_steps_fraction=0.0", "enable_checkpointing=false", "log_period=1",
         "megablox=false", "sparse_matmul=false", "skip_jax_distributed_system=True",
         "base_output_directory=/tmp/muon_esdeger", "weight_dtype=float32", "grad_dtype=float32", "mu_dtype=float32",
         "attention=dot_product", "data_shuffle_seed=0", "init_weights_seed=0", "enable_tensorboard=false"]
KOLLAR = {"optax_muon": ["muon_type=optax_muon"],
          "maxtext_muon_a2a": ["muon_type=maxtext_muon", "muon_use_all_to_all=true"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--maxtext", required=True)
    ap.add_argument("--py", default=sys.executable)
    ap.add_argument("--cikti", default="raporlar/aot_12b/muon_esdeger.json")
    a = ap.parse_args()
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "XLA_FLAGS": "--xla_force_host_platform_device_count=8"}
    sonuc = {}
    for ad, ek in KOLLAR.items():
        son = {}
        for kv in MIMARI_KUCUK + ORTAK + ek + [f"run_name=esdeger_{ad}"]:
            son[kv.split("=", 1)[0]] = kv
        cmd = [a.py, "-m", "maxtext.trainers.pre_train.train", os.path.join(a.maxtext, "src/maxtext/configs/base.yml"),
               *son.values()]
        p = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd="/tmp")
        log = p.stdout + p.stderr
        kayip = [float(x) for x in re.findall(r"completed step: \d+.*?loss: ([\d.]+)", log)]
        sonuc[ad] = {"donus": p.returncode, "kayip": kayip}
        if p.returncode != 0:
            sonuc[ad]["hata"] = log.splitlines()[-25:]
        print(ad, p.returncode, kayip, flush=True)
    a_, b_ = sonuc["optax_muon"]["kayip"], sonuc["maxtext_muon_a2a"]["kayip"]
    if a_ and len(a_) == len(b_):
        sonuc["en_buyuk_mutlak_fark"] = max(abs(x - y) for x, y in zip(a_, b_))
    os.makedirs(os.path.dirname(a.cikti) or ".", exist_ok=True)
    with open(a.cikti, "w") as f:
        json.dump(sonuc, f, indent=1)
    print(json.dumps({k: v for k, v in sonuc.items() if k == "en_buyuk_mutlak_fark"}))


if __name__ == "__main__":
    main()
