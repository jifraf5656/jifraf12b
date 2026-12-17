"""Uzun onarım koşusunun üç programını v5e-8 için AOT derleyip çip başı belleği ölçer (17 Ara 2026).

Koşucu (kaggle/onarim_uzun_tpu.py) her oturumda üç ayrı XLA programı çalıştırır:
  egitim  : train.train_step (Muon maxtext_muon + all_to_all, bf16 durum, stokastik yuvarlama)
  eval    : train.eval_step (TR bpb için, logical_axis_rules_for_eval ile)
  sinav   : maxtext_uzun_yama.py'nin eklediği sinav_tr adımı (son K hedef konumunun logitleri)
Programlar sırayla çalışır, aynı anda yalnız eğitim durumu (parametre + mu) bellekte kalır. Bu yüzden her biri
tek başına 15,75 GiB'a sığmalı. Yamalı train.py gerekmez: yamanın yardımcı kodu train modülüne exec edilir.

Kullanım (TPU yok, CPU'da; MaxText a652251 kurulu ortam):
  python scripts/onarim/aot_uzun.py --maxtext /yol/maxtext --cikti raporlar/onarim_uzun_aot.json
  python scripts/onarim/aot_uzun.py --yalniz muon_pdb4 --program egitim sinav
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
HBM_GiB = 15.75          # v5e çip başı kullanılabilir HBM (XLA'nın bildirdiği sınır)
SEQ = 2048
BURADA = os.path.dirname(os.path.abspath(__file__))

TOPOLOJI = ["compile_topology=v5e-8", "compile_topology_num_slices=1", "skip_jax_distributed_system=True",
            "base_output_directory=/tmp/aot_uzun", "enable_checkpointing=false"]
Q48 = ["model_name=qwen3-30b-a3b-base", "override_model_config=True", "num_experts=48", "logits_via_embedding=false",
       "megablox=true", "sparse_matmul=true", "capacity_factor=-1.0", "load_balance_loss_weight=0.001"]
ORTAK = ["weight_dtype=bfloat16", "grad_dtype=bfloat16", "mu_dtype=bfloat16", "param_update_stochastic_rounding=true",
         "ici_fsdp_parallelism=8", "remat_policy=full", "num_vocab_tiling=4", "scan_layers=true",
         f"max_target_length={SEQ}", "dtype=bfloat16", "steps=15261", "learning_rate=2e-5", "lr_schedule_type=wsd",
         "warmup_steps_fraction=0.02", "wsd_decay_steps_fraction=0.1", "learning_rate_final_fraction=0.1"]
MUON = ["opt_type=muon", "muon_type=maxtext_muon", "muon_use_all_to_all=true", "muon_consistent_rms=0.2",
        "muon_weight_decay=0.1", "adam_b1=0.9", "adam_b2=0.95", "adam_weight_decay=0.0"]
ADAMW = ["opt_type=adamw", "adam_b1=0.9", "adam_b2=0.95", "adam_weight_decay=0.1"]


def yapi(opt, pdb, ga):
    return Q48 + ORTAK + opt + [f"per_device_batch_size={pdb}", f"gradient_accumulation_steps={ga}",
                                f"eval_per_device_batch_size={pdb}"]


YAPILAR = {
    "muon_pdb4": yapi(MUON, 4, 1),        # koşucunun varsayılanı
    "muon_pdb2_ga2": yapi(MUON, 2, 2),    # OOM yedeği (aynı 65.536 token/adım)
    "adamw_pdb4": yapi(ADAMW, 4, 1),      # JIFRAF_OPT=adamw seçeneği
}

# ---------------------------------------------------------------- alt süreç: tek yapılandırma, istenen programlar
ALT = r'''
import json, os, sys, time, functools
import jax, jax.numpy as jnp
from maxtext.configs import pyconfig
from maxtext.trainers.pre_train import train_compile as tc
from maxtext.trainers.pre_train import train as T
from maxtext.utils import maxtext_utils, sharding, max_utils

sys.path.insert(0, os.environ["JIFRAF_BURADA"])
import maxtext_uzun_yama as Y
exec(Y.YARDIMCI, T.__dict__)  # _jifraf_sinav_fn train modülünün ad alanında, yamadaki haliyle

# train.py main() bu bayrağı koyar; olmadan stokastik yuvarlamanın RNG'si eğitim adımını 22,8 GiB'a çıkarıyor
os.environ["LIBTPU_INIT_ARGS"] = os.environ.get("LIBTPU_INIT_ARGS", "") + " --xla_tpu_spmd_rng_bit_generator_unsafe=true"
programlar = json.loads(os.environ["JIFRAF_PROGRAMLAR"])
K = int(os.environ.get("JIFRAF_SINAV_K", "16"))
jax.config.update("jax_default_prng_impl", "unsafe_rbg")
config = pyconfig.initialize(sys.argv)
jax.config.update("jax_default_prng_impl", config.prng_impl)
jax.config.update("jax_use_shardy_partitioner", config.shardy)
mesh = tc.get_topology_mesh(config)
args, kwargs, smesh, _, model = tc.get_shaped_inputs(mesh, config)
params_sh, smesh = sharding.maybe_update_params_sharding_with_opt(config, smesh)
girdi_sh = sharding.build_zero1_input_state_mesh_shardings(config, smesh, params_sh)


def olc(ad, derlenmis, t0):
    m = derlenmis.memory_analysis()
    d = {"sn": round(time.time() - t0, 1)}
    if m is not None:
        a, o, al, tmp = (m.argument_size_in_bytes, m.output_size_in_bytes, m.alias_size_in_bytes,
                         m.temp_size_in_bytes)
        d.update(arguman_GiB=round(a / 2**30, 2), cikti_GiB=round(o / 2**30, 2), takma_GiB=round(al / 2**30, 2),
                 gecici_GiB=round(tmp / 2**30, 2), yerlesik_GiB=round((a + o - al + tmp) / 2**30, 2))
        p = getattr(m, "peak_memory_in_bytes", None)
        if p:
            d["tepe_GiB"] = round(p / 2**30, 2)
    print("JIFRAF_AOT", json.dumps({ad: d}), flush=True)


if "egitim" in programlar:
    veri_sh = sharding.get_batch_sharding_for_batch(config, sharding.get_input_data_sharding(config, mesh), args[1])
    f, ins, outs, st, don = maxtext_utils.get_functional_train_with_signature(
        T.train_step, veri_sh, girdi_sh, model, config, params_sh)
    t0 = time.time()
    c = tc.jit_and_compile(f, args, kwargs, mesh, ins, outs, st, don, config,
                           T.logical_axis_rules(config.logical_axis_rules))
    olc("egitim", c, t0)
    del c

ev_veri = sharding.get_input_data_sharding(config, mesh, rules=config.logical_axis_rules_for_eval)
ev_toplu = maxtext_utils.get_shaped_batch(config, batch_sharding=ev_veri, is_eval=True)
for ad, adim in (("eval", T.eval_step), ("sinav", T._jifraf_sinav_fn(K))):
    if ad not in programlar:
        continue
    f, ins, outs, st, don = maxtext_utils.get_functional_eval_with_signature(adim, ev_veri, smesh, model, config)
    t0 = time.time()
    c = tc.jit_and_compile(f, (args[0], ev_toplu), {}, mesh, ins, outs, st, don, config,
                           T.logical_axis_rules(config.logical_axis_rules_for_eval))
    olc(ad, c, t0)
    del c
'''


def derle(py, mt, ad, ayar, programlar, k):
    env = dict(os.environ, JIFRAF_BURADA=BURADA, JIFRAF_PROGRAMLAR=json.dumps(programlar), JIFRAF_SINAV_K=str(k))
    t = time.time()
    p = subprocess.run([py, "-c", ALT, os.path.join(mt, "src/maxtext/configs/base.yml"), *ayar, *TOPOLOJI,
                        f"run_name=aot_{ad}"], capture_output=True, text=True, cwd="/tmp", env=env)
    log = p.stdout + p.stderr
    sonuc = {}
    for satir in log.splitlines():
        if satir.startswith("JIFRAF_AOT "):
            sonuc.update(json.loads(satir[len("JIFRAF_AOT "):]))
    for prg, d in sonuc.items():
        olcu = d.get("tepe_GiB", d.get("yerlesik_GiB"))
        d["sigiyor"] = olcu is not None and olcu <= HBM_GiB
    m = re.search(r"HLO temporaries \(([\d.]+)G\) exceeds available HBM.*?HLO module: jit_(\w+)", log, re.S)
    if m:  # derleyici sığmadığını söyledi: geçici bellek ihtiyacını kaydet
        prg = {"train_step": "egitim", "eval_step": "eval"}.get(m.group(2), "sinav")
        sonuc[prg] = {"gecici_ihtiyac_GiB": float(m.group(1)), "sigiyor": False}
    if p.returncode != 0 and not m:
        sonuc["hata"] = "\n".join(l for l in log.splitlines()[-30:] if "Config param" not in l)
    return sonuc, log, round(time.time() - t, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maxtext", default=os.environ.get("JIFRAF_MT"), required="JIFRAF_MT" not in os.environ)
    ap.add_argument("--py", default=sys.executable)
    ap.add_argument("--cikti", default="raporlar/onarim_uzun_aot.json")
    ap.add_argument("--yalniz", nargs="*")
    ap.add_argument("--program", nargs="*", default=["egitim", "eval", "sinav"])
    ap.add_argument("--k", type=int, default=32, help="sinav_npz.py'nin K değeri (en uzun seçenek, 2'nin kuvveti)")
    a = ap.parse_args()
    sonuc = json.load(open(a.cikti)) if os.path.exists(a.cikti) else {}
    logdiz = os.path.splitext(a.cikti)[0] + "_log"
    os.makedirs(logdiz, exist_ok=True)
    for ad, ayar in YAPILAR.items():
        if a.yalniz and ad not in a.yalniz:
            continue
        r, log, sn = derle(a.py, a.maxtext, ad, ayar, a.program, a.k)
        with open(os.path.join(logdiz, f"{ad}.log"), "w") as f:
            f.write("\n".join(l for l in log.splitlines() if "Config param" not in l))
        sonuc[ad] = {"ayarlar": ayar, "toplam_sn": sn,
                     "programlar": {**sonuc.get(ad, {}).get("programlar", {}), **{k: v for k, v in r.items() if k != "hata"}}}
        if "hata" in r:
            sonuc[ad]["hata"] = r["hata"]
        print(ad, json.dumps(sonuc[ad]["programlar"], ensure_ascii=False), flush=True)
        if "hata" in r:
            print(r["hata"])
        sonuc["hbm_GiB"] = HBM_GiB
        json.dump(sonuc, open(a.cikti, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
