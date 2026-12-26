"""HF Qwen3-MoE (ör. Qwen/Qwen3-30B-A3B-Base) -> REAP ile budanmış MaxText params kaydı (qwen3_moe, scan_layers=true).

Budama fiziksel: her katmanda REAP puanlarıyla tutulan K uzmanın ağırlıkları ve router satırları alınır, gerisi atılır.
Bu, reap_qwen3.py'nin ölçtüğü "-inf maskeli" modelle birebir aynı modeldir (softmax tutulan uzmanlar üzerinde).

Parça parça çalışır: safetensors parçaları sırayla (isteğe bağlı indirilerek) açılır, işi biten silinebilir (--sil-parca).
Bellek: hedef dtype'ta tüm budanmış model (bf16'da ~24 GB) + bir parça.

Çıktı düzeni MaxText'in kendi dönüştürücüsüyle aynı (checkpoint_conversion/standalone_scripts/convert_qwen3_moe.py):
  decoder.layers.self_attention.{query,key,value}.kernel (d, L, H, hd), out.kernel (H, L, hd, d), *_norm.scale (hd, L)
  decoder.layers.moe_block.gate.kernel (d, L, K), wi_0/wi_1 (K, L, d, f), wo (K, L, f, d)
  decoder.logits_dense.kernel (d, V), token_embedder.embedding (V, d), decoder.decoder_norm.scale (d,)
MaxText'te: load_parameters_path=OUT/0/items, model_name=qwen3-30b-a3b-base num_experts=K logits_via_embedding=false.

Kullanım:
  python qwen3moe_hf2mt.py --hf Qwen/Qwen3-30B-A3B-Base --indir /tmp/qwen --puanlar reap_puanlari.json --K 48 --out /tmp/q48 --sil-parca
  python qwen3moe_hf2mt.py --hf /yerel/hf_dizini --out /tmp/tam            # budamasız (test)
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import time
from pathlib import Path

import ml_dtypes
import numpy as np


def log(*a):
    print(f"[hf2mt {time.strftime('%H:%M:%S')}]", *a, flush=True)


def tutulanlar(puanlar_yol: str | None, K: int | None, L: int, E: int) -> list[list[int]]:
    if not puanlar_yol:
        return [list(range(E))] * L
    p = json.load(open(puanlar_yol))
    out = []
    for i in range(L):
        t = sorted(int(x) for x in p[str(i)]["tutulan"][str(K)])
        assert len(t) == K and len(set(t)) == K and max(t) < E, (i, len(t))
        out.append(t)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", required=True, help="HF depo adı ya da yerel dizin")
    ap.add_argument("--indir", default="/tmp/qwen_hf", help="HF depo adı verilirse indirme dizini")
    ap.add_argument("--puanlar", default=None, help="reap_qwen3.py çıktısı reap_puanlari.json")
    ap.add_argument("--K", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    ap.add_argument("--sil-parca", action="store_true")
    a = ap.parse_args(argv)
    dt = ml_dtypes.bfloat16 if a.dtype == "bfloat16" else np.float32

    yerel = os.path.isdir(a.hf)
    d = Path(a.hf if yerel else a.indir)
    if not yerel:
        from huggingface_hub import hf_hub_download, snapshot_download
        snapshot_download(a.hf, local_dir=str(d), allow_patterns=["*.json"])
    c = json.loads((d / "config.json").read_text())
    L, D, H, KV, hd = c["num_hidden_layers"], c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
    E = c.get("num_experts", c.get("num_local_experts"))   # hub: num_experts; transformers 5 kaydı: num_local_experts
    F, V = c["moe_intermediate_size"], c["vocab_size"]
    tavan = c.get("rope_theta", (c.get("rope_parameters") or {}).get("rope_theta"))
    assert float(tavan) == 1e6 and abs(c.get("rms_norm_eps", 1e-6) - 1e-6) < 1e-12, "MaxText qwen3_moe ayarlarıyla uyuşmuyor"
    assert c.get("mlp_only_layers", []) == [] and c.get("decoder_sparse_step", 1) == 1, "yoğun katmanlı Qwen3-MoE desteklenmiyor"
    tut = tutulanlar(a.puanlar, a.K, L, E)
    K = len(tut[0])
    ters = [{e: j for j, e in enumerate(t)} for t in tut]
    log(f"{L} katman, d {D}, {E} -> {K} uzman, f {F}, V {V}, dtype {a.dtype}")

    z = lambda *s: np.zeros(s, dtype=dt)
    dec = {
        "decoder_norm": {"scale": z(D)},
        "logits_dense": {"kernel": z(D, V)},
        "layers": {
            "pre_self_attention_layer_norm": {"scale": z(D, L)},
            "post_self_attention_layer_norm": {"scale": z(D, L)},
            "self_attention": {"query": {"kernel": z(D, L, H, hd)}, "key": {"kernel": z(D, L, KV, hd)},
                               "value": {"kernel": z(D, L, KV, hd)}, "out": {"kernel": z(H, L, hd, D)},
                               "query_norm": {"scale": z(hd, L)}, "key_norm": {"scale": z(hd, L)}},
            "moe_block": {"gate": {"kernel": z(D, L, K)}, "wi_0": z(K, L, D, F), "wi_1": z(K, L, D, F), "wo": z(K, L, F, D)},
        },
    }
    emb = z(V, D)
    ly, at, mo = dec["layers"], dec["layers"]["self_attention"], dec["layers"]["moe_block"]
    dolan = set()

    def koy(ad: str, w: np.ndarray):
        if ad == "model.embed_tokens.weight":
            emb[...] = w
        elif ad == "lm_head.weight":
            dec["logits_dense"]["kernel"][...] = w.T
        elif ad == "model.norm.weight":
            dec["decoder_norm"]["scale"][...] = w
        else:
            p = ad.split(".")
            assert p[0] == "model" and p[1] == "layers", ad
            i, r = int(p[2]), ".".join(p[3:])
            if r == "input_layernorm.weight":
                ly["pre_self_attention_layer_norm"]["scale"][:, i] = w
            elif r == "post_attention_layernorm.weight":
                ly["post_self_attention_layer_norm"]["scale"][:, i] = w
            elif r == "self_attn.q_proj.weight":
                at["query"]["kernel"][:, i] = w.T.reshape(D, H, hd)
            elif r == "self_attn.k_proj.weight":
                at["key"]["kernel"][:, i] = w.T.reshape(D, KV, hd)
            elif r == "self_attn.v_proj.weight":
                at["value"]["kernel"][:, i] = w.T.reshape(D, KV, hd)
            elif r == "self_attn.o_proj.weight":
                at["out"]["kernel"][:, i] = w.T.reshape(H, hd, D)
            elif r == "self_attn.q_norm.weight":
                at["query_norm"]["scale"][:, i] = w
            elif r == "self_attn.k_norm.weight":
                at["key_norm"]["scale"][:, i] = w
            elif r == "mlp.gate.weight":                      # (E, D) -> tutulan satırlar -> (D, K)
                mo["gate"]["kernel"][:, i] = w[tut[i]].T
            elif r.startswith("mlp.experts."):
                e, n = int(p[5]), p[6]
                j = ters[i].get(e)
                if j is None:
                    return False                              # budanan uzman
                if n == "gate_proj":
                    mo["wi_0"][j, i] = w.T
                elif n == "up_proj":
                    mo["wi_1"][j, i] = w.T
                elif n == "down_proj":
                    mo["wo"][j, i] = w.T
                else:
                    raise KeyError(ad)
            else:
                raise KeyError(ad)
        return True

    idx = d / "model.safetensors.index.json"
    harita = json.loads(idx.read_text())["weight_map"] if (idx.exists() or not yerel) else None
    if harita is None:
        parcalar = ["model.safetensors"]
    else:
        parcalar = sorted(set(harita.values()))

    def getir(ad):
        if not (d / ad).exists():
            if yerel:
                raise FileNotFoundError(d / ad)
            t0 = time.time()
            hf_hub_download(a.hf, ad, local_dir=str(d))
            log(f"indirildi {ad} ({time.time() - t0:.0f} sn)")
        return d / ad

    from safetensors.numpy import load_file
    sayac = {"tensor": 0, "atilan": 0}
    with cf.ThreadPoolExecutor(1) as hav:          # bir sonraki parça önden iner
        gelen = hav.submit(getir, parcalar[0])
        for k, ad in enumerate(parcalar):
            yol = gelen.result()
            if k + 1 < len(parcalar):
                gelen = hav.submit(getir, parcalar[k + 1])
            W = load_file(str(yol))
            for n, w in W.items():
                ok = koy(n, np.asarray(w).astype(dt))
                sayac["tensor" if ok else "atilan"] += 1
                if ok:
                    dolan.add(n)
            del W
            if a.sil_parca and not yerel:
                os.remove(yol)
            log(f"parça {k + 1}/{len(parcalar)} {ad} | {sayac}")
    if c.get("tie_word_embeddings") and "lm_head.weight" not in dolan:
        dec["logits_dense"]["kernel"][...] = emb.T
        dolan.add("lm_head.weight")
    beklenen = 3 + L * (9 + 3 * K)
    assert len(dolan) == beklenen, f"eksik tensör: {len(dolan)} / {beklenen}"

    import orbax.checkpoint as ocp
    tree = {"params": {"params": {"decoder": dec, "token_embedder": {"embedding": emb}}}}
    t0 = time.time()
    # Kaggle TPU VM diskinde 24 GB yazımı orbax'ın eşzamansız kaydının 1200 sn sınırını aşıyordu
    # (TimeoutError: write_metadata_after_commits) → eşzamanlı kayıt + uzun zaman aşımı.
    sec = dict(enable_async_checkpointing=False)
    try:
        sec["async_options"] = ocp.options.AsyncOptions(timeout_secs=4 * 3600)
    except AttributeError:
        pass
    mgr = ocp.CheckpointManager(os.path.abspath(a.out), item_names=("items",),
                                options=ocp.CheckpointManagerOptions(**sec))
    mgr.save(0, args=ocp.args.Composite(items=ocp.args.PyTreeSave(tree)))
    mgr.wait_until_finished()
    n = sum(x.size for x in [emb] + [v for v in _yapraklar(dec)])
    ozet = {"katman": L, "uzman_once": E, "uzman_sonra": K, "parametre": int(n), "dtype": a.dtype,
            "puanlar": a.puanlar, "kayit": os.path.join(a.out, "0", "items"), "kayit_sn": round(time.time() - t0)}
    Path(a.out, "hf2mt_ozet.json").write_text(json.dumps(ozet, indent=1))
    log("tamam", ozet)


def _yapraklar(t):
    for v in t.values():
        if isinstance(v, dict):
            yield from _yapraklar(v)
        else:
            yield v


if __name__ == "__main__":
    main()
