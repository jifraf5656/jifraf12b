"""Onarım hattının CPU uçtan uca denetimi (küçük rastgele Qwen3-MoE ile).

1) torch: küçük rastgele Qwen3MoE (8 uzman, top-2) + sahte REAP puanları (katman başına 6 uzman tutulur);
   budanmış HF modeli kurulur ve TR ölçüm setinde eq0 bpb'si torch ile hesaplanır (referans).
2) qwen3moe_hf2mt.py ile budanmış MaxText kaydı (float32).
3) eval_tr.py ile ölçüm npz'i, veri_onarim.py ile (sızıntısız) küçük eğitim verisi.
4) Yamalı MaxText ile 3 adım eğitim, her adımda TR bpb: adım 1 (lr=0, ısınma başı) referansla aynı olmalı;
   ayrıca kaydın kendisi (adım 0) için ikinci bir yol olarak train.py yerine eval tekrarına gerek yok.

  python test_onarim_cpu.py --torch-py /home/claude/tv/bin/python --mt-py /home/claude/mtv/bin/python \
      --maxtext /home/claude/ext/maxtext --eval tr_alt14.jsonl --is /tmp/onarim_test
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

BURA = Path(__file__).resolve().parent

TORCH_ADIM = r'''
import json, math, sys, numpy as np, torch
from pathlib import Path
sys.path.insert(0, %(bura)r)
from eval_tr import eval_pencereleri, jsonl_oku
from transformers import AutoTokenizer, Qwen3MoeConfig, Qwen3MoeForCausalLM
torch.manual_seed(0)
IS = Path(%(is_)r); IS.mkdir(parents=True, exist_ok=True)
tok = AutoTokenizer.from_pretrained(%(tok)r)
KW = dict(vocab_size=151936, hidden_size=64, intermediate_size=128, moe_intermediate_size=32,
    num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
    num_experts_per_tok=2, norm_topk_prob=True, rope_theta=1e6, rms_norm_eps=1e-6, tie_word_embeddings=False,
    max_position_embeddings=4096, decoder_sparse_step=1, mlp_only_layers=[], output_router_logits=False)
cfg = Qwen3MoeConfig(num_experts=8, **KW)
m = Qwen3MoeForCausalLM(cfg).float().eval()
with torch.no_grad():                       # rastgele ilk değerler küçük; uzmanlar ayrışsın diye ölçek büyüt
    for n, p in m.named_parameters():
        if p.dim() >= 2:
            p.mul_(8.0 if "gate.weight" in n else 3.0)
m.save_pretrained(IS / "hf", safe_serialization=True)
tok.save_pretrained(IS / "hf")
rng = np.random.default_rng(0)
tut = {str(i): {"tutulan": {"6": sorted(rng.choice(8, 6, replace=False).tolist())}} for i in range(2)}
json.dump(tut, open(IS / "reap_puanlari.json", "w"))
# budanmış HF modeli
cfg6 = Qwen3MoeConfig(num_experts=6, **KW)
m6 = Qwen3MoeForCausalLM(cfg6).float().eval()
sd = m.state_dict(); sd6 = {}
for k, v in sd.items():                     # transformers 5: uzmanlar bellekte birleşik (E, ...) tensör
    p = k.split(".")
    if ".mlp.gate.weight" in k or ".mlp.experts." in k:
        assert v.shape[0] == 8, (k, v.shape)
        sd6[k] = v[tut[p[2]]["tutulan"]["6"]].clone()
    else:
        sd6[k] = v
eksik = m6.load_state_dict(sd6, strict=True)
docs = jsonl_oku(Path(%(eval)r), "text", %(nbelge)d)
ids = [tok(d["text"], add_special_tokens=False)["input_ids"] for d in docs]
bayt = sum(len(d["text"].encode()) for d in docs)
sep = tok.convert_tokens_to_ids("<|endoftext|>")
akis, belge, pen = eval_pencereleri(ids, sep, 1024, 512)
nll = 0.0; say = 0
with torch.no_grad():
    for (s, e, sb) in pen:
        x = torch.from_numpy(akis[s:e][None])
        lg = m6(x).logits[0].float()
        hed = torch.from_numpy(akis[s + 1:e + 1])
        ok = torch.from_numpy(belge[s + 1:e + 1] >= 0); ok[:sb] = False
        nll += float(torch.nn.functional.cross_entropy(lg[ok], hed[ok], reduction="sum")); say += int(ok.sum())
r = {"bpb": nll / math.log(2) / bayt, "nll": nll, "sayilan": say, "bayt": bayt, "pencere": len(pen)}
json.dump(r, open(IS / "torch_ref.json", "w")); print("torch referans", r, flush=True)
'''


def kos(cmd, **kw):
    print("$", " ".join(map(str, cmd))[:300], flush=True)
    subprocess.run(list(map(str, cmd)), check=True, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--torch-py", required=True)
    ap.add_argument("--mt-py", required=True)
    ap.add_argument("--maxtext", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--tok", default=None, help="Qwen3 tokenizer dizini (vars.: MaxText'in kendi kopyası)")
    ap.add_argument("--is", dest="is_", default="/tmp/onarim_test")
    ap.add_argument("--belge", type=int, default=24)
    a = ap.parse_args()
    tok = a.tok or os.path.join(a.maxtext, "src/maxtext/assets/tokenizers/qwen3-tokenizer")
    IS = Path(a.is_); IS.mkdir(parents=True, exist_ok=True)
    kos([a.torch_py, "-c", TORCH_ADIM % {"bura": str(BURA), "is_": str(IS), "tok": tok, "eval": a.eval,
                                       "nbelge": a.belge}])
    ref = json.load(open(IS / "torch_ref.json"))

    # ölçüm ve eğitim verisi
    ev = IS / "eval_ilk.jsonl"
    with open(a.eval, encoding="utf-8") as f, open(ev, "w", encoding="utf-8") as g:
        for i, l in enumerate(x for x in f if x.strip()):
            if i < a.belge:
                g.write(l)
    egit = IS / "egit_tr.jsonl"                 # ölçüm metinlerinden kelime sırası ters çevrilmiş sahte eğitim metni
    with open(a.eval, encoding="utf-8") as f, open(egit, "w", encoding="utf-8") as g:
        for l in f:
            if l.strip():
                t = json.loads(l)["text"]
                g.write(json.dumps({"text": " ".join(reversed(t.split()))}, ensure_ascii=False) + "\n")
    kos([a.mt_py, BURA / "eval_tr.py", "--tok", tok, "--eval", ev, "--satir", 1024, "--toplu", 4, "--out", IS / "eval.npz"])
    kos([a.mt_py, BURA / "veri_onarim.py", "--tok", tok, "--eval", a.eval, "--out", IS / "veri", "--mtok", 0.15,
         "--tr", 1.0, "--yerel-tr", egit, "--val-belge", 8])
    ozet = json.load(open(IS / "veri" / "veri_ozet.json"))
    assert ozet["kaynaklar"]["tr"]["sizinti"] <= 3, "ters metnin çoğu sızıntı sayılmamalı"
    kos([a.mt_py, BURA / "qwen3moe_hf2mt.py", "--hf", IS / "hf", "--puanlar", IS / "reap_puanlari.json", "--K", 6,
         "--out", IS / "mt", "--dtype", "float32"])
    kos([a.mt_py, BURA / "maxtext_eval_yama.py", a.maxtext])

    jl = IS / "mt_eval.jsonl"
    if jl.exists():
        jl.unlink()
    env = dict(os.environ, JIFRAF_EVAL_NPZ=str(IS / "eval.npz"), JIFRAF_EVAL_JSONL=str(jl), JAX_PLATFORMS="cpu")
    veri = IS / "veri"
    args = [a.mt_py, "-u", "-m", "maxtext.trainers.pre_train.train", os.path.join(a.maxtext, "src/maxtext/configs/base.yml"),
            "model_name=qwen3-30b-a3b-base", "override_model_config=True", "base_emb_dim=64", "base_mlp_dim=32",
            "base_moe_mlp_dim=32", "base_num_query_heads=4", "base_num_kv_heads=2", "base_num_decoder_layers=2",
            "head_dim=16", "num_experts=6", "num_experts_per_tok=2", "logits_via_embedding=false",
            "weight_dtype=float32", "dtype=float32", "matmul_precision=highest", "megablox=false", "sparse_matmul=true",
            "capacity_factor=-1.0", "load_balance_loss_weight=0.0", "attention=dot_product",
            f"load_parameters_path={IS / 'mt' / '0' / 'items'}", "run_name=onarim_test",
            f"base_output_directory={IS / 'cikti'}", "steps=3", "learning_rate_schedule_steps=3",
            "warmup_steps_fraction=0.34", "learning_rate=1e-3", "opt_type=adamw", "per_device_batch_size=4",
            "max_target_length=1024", "eval_interval=1", "eval_steps=1", "dataset_type=grain", "grain_file_type=mmap_npy",
            f"grain_train_files={IS / 'idx' / 'tr'}|{veri / 'tr_train'}", f"grain_eval_files={IS / 'idx' / 'v_tr'}|{veri / 'tr_val'}",
            f"mmap_eod_id={ozet['eod']}", "reset_attention_mask=false", "eod_mask_loss=false", "grain_worker_count=0",
            "tokenizer_type=huggingface", f"tokenizer_path={tok}", "enable_checkpointing=false",
            "skip_jax_distributed_system=True", "log_period=1", "enable_tensorboard=false"]
    kos(args, env=env)
    sat = [json.loads(l) for l in open(jl)]
    print("MaxText TR bpb:", [(s["adim"], round(s["bpb"], 5)) for s in sat])
    print("torch referans :", round(ref["bpb"], 5))
    fark = abs(sat[0]["bpb"] - ref["bpb"]) / ref["bpb"]
    sonuc = {"torch": ref, "maxtext": sat, "goreli_fark_adim1": fark, "sayilan_esit": int(sat[0]["sayilan"]) == ref["sayilan"]}
    (IS / "test_sonuc.json").write_text(json.dumps(sonuc, indent=1))
    assert sonuc["sayilan_esit"], (sat[0]["sayilan"], ref["sayilan"])
    assert fark < 2e-3, f"MaxText ile torch bpb farkı büyük: {fark:.2e}"
    assert sat[-1]["bpb"] < sat[0]["bpb"], "eğitim TR bpb'yi düşürmedi"
    print("TAMAM: dönüştürücü + ölçüm + eğitim hattı tutarlı", flush=True)


if __name__ == "__main__":
    sys.exit(main())
