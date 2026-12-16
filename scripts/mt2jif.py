"""MaxText eğitim checkpoint'i (yoğun Qwen3, scan_layers=true) -> eq1a.py'nin 'sd' biçimi (.pt) ve isteğe bağlı HF klasörü.
hf2mt.py'nin tam tersi; yalnız params okunur (opt_state'e dokunulmaz, TPU gerekmez, JAX_PLATFORMS=cpu).
Kullanım: python mt2jif.py CKPT_KOK OUT.pt [ADIM|son] [--hf HF_TOHUM_DIR HF_OUT_DIR]
  CKPT_KOK: .../faz1/checkpoints (içinde 4000/, 4400/ ...)  ya da doğrudan .../4400/items
  Çıktı: {"sd": JifrafLM state_dict (fp32), "bias": logit bias, "adim": N}  -> eq1a.py --gomme OUT.pt
Ardından eq1a.py tohum_yukle 'sd' yolunu kullanır (Belebele/XCOPA/biçim, Qwen ile eşli bootstrap)."""
import sys, os, json, shutil
import numpy as np


def bul_items(kok, adim="son"):
    if os.path.basename(kok.rstrip("/")) == "items":
        return kok, int(os.path.basename(os.path.dirname(kok.rstrip("/"))) or 0)
    adimlar = sorted(int(d) for d in os.listdir(kok) if d.isdigit() and os.path.isdir(os.path.join(kok, d, "items")))
    assert adimlar, f"checkpoint yok: {kok}"
    n = adimlar[-1] if adim in (None, "son") else int(adim)
    assert n in adimlar, (n, adimlar)
    return os.path.join(kok, str(n), "items"), n


def params_oku(items):
    """Yalnız params alt ağacını numpy olarak geri yükler (çoklu çip sharding'i CPU'da gerekmez)."""
    import orbax.checkpoint as ocp
    from etils import epath
    items = os.path.abspath(items)
    ck = ocp.PyTreeCheckpointer()
    meta = ocp.PyTreeCheckpointHandler().metadata(epath.Path(items))
    agac = getattr(meta, "tree", meta)
    pm = agac["params"]
    import jax
    ra = jax.tree.map(lambda _: ocp.RestoreArgs(restore_type=np.ndarray), pm)
    try:
        r = ck.restore(items, args=ocp.args.PyTreeRestore(item={"params": pm}, restore_args={"params": ra}, partial_restore=True))
    except TypeError:  # eski orbax: partial_restore yok -> tüm ağaç (opt_state dahil, RAM ~10 GB)
        ra_tum = jax.tree.map(lambda _: ocp.RestoreArgs(restore_type=np.ndarray), agac)
        r = ck.restore(items, args=ocp.args.PyTreeRestore(item=agac, restore_args=ra_tum))
    p = r["params"]
    p = p.get("params", p)
    return jax.tree.map(lambda x: np.asarray(x, dtype=np.float32), p)


def mt_to_sd(p):
    d = p["decoder"]
    ly, at, mlp = d["layers"], d["layers"]["self_attention"], d["layers"]["mlp"]
    L = ly["pre_self_attention_layer_norm"]["scale"].shape[1]  # katman ekseni 1 (param_scan_axis)
    k = lambda x, i: x[:, i] if x.ndim >= 2 else x
    sd = {"embed.weight": p["token_embedder"]["embedding"], "final_norm.weight": d["decoder_norm"]["scale"],
          "lm_head.weight": d["logits_dense"]["kernel"].T}
    for i in range(L):
        b = f"blocks.{i}."
        q = at["query"]["kernel"][:, i]          # D,H,hd
        D = q.shape[0]
        sd[b + "n1.weight"] = ly["pre_self_attention_layer_norm"]["scale"][:, i]
        sd[b + "n2.weight"] = ly["post_self_attention_layer_norm"]["scale"][:, i]
        sd[b + "attn.wq.weight"] = q.reshape(D, -1).T
        sd[b + "attn.wk.weight"] = at["key"]["kernel"][:, i].reshape(D, -1).T
        sd[b + "attn.wv.weight"] = at["value"]["kernel"][:, i].reshape(D, -1).T
        o = at["out"]["kernel"][:, i]            # H,hd,D
        sd[b + "attn.wo.weight"] = o.reshape(-1, o.shape[-1]).T
        sd[b + "attn.q_norm.weight"] = at["query_norm"]["scale"][:, i]
        sd[b + "attn.k_norm.weight"] = at["key_norm"]["scale"][:, i]
        sd[b + "ffn.w1.weight"] = mlp["wi_0"]["kernel"][:, i].T
        sd[b + "ffn.w3.weight"] = mlp["wi_1"]["kernel"][:, i].T
        sd[b + "ffn.w2.weight"] = mlp["wo"]["kernel"][:, i].T
    bias = d["logits_dense"].get("bias")
    return {kk: np.ascontiguousarray(v) for kk, v in sd.items()}, bias


def sd_to_hf(sd):
    """JifrafLM anahtarları -> HF Qwen3 anahtarları (tohum_hf.jifraf_to_hf_sd ile aynı eşleme)."""
    y = {"model.embed_tokens.weight": sd["embed.weight"], "model.norm.weight": sd["final_norm.weight"],
         "lm_head.weight": sd["lm_head.weight"]}
    L = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("blocks."))
    for i in range(L):
        p, b = f"model.layers.{i}.", f"blocks.{i}."
        for hk, jk in [("input_layernorm", "n1"), ("post_attention_layernorm", "n2"), ("self_attn.q_proj", "attn.wq"),
                       ("self_attn.k_proj", "attn.wk"), ("self_attn.v_proj", "attn.wv"), ("self_attn.o_proj", "attn.wo"),
                       ("self_attn.q_norm", "attn.q_norm"), ("self_attn.k_norm", "attn.k_norm"),
                       ("mlp.gate_proj", "ffn.w1"), ("mlp.up_proj", "ffn.w3"), ("mlp.down_proj", "ffn.w2")]:
            y[p + hk + ".weight"] = sd[b + jk + ".weight"]
    return y


def main(argv):
    hf_args = None
    if "--hf" in argv:
        j = argv.index("--hf"); hf_args = argv[j + 1:j + 3]; argv = argv[:j] + argv[j + 3:]
    kok, out = argv[0], argv[1]
    items, n = bul_items(kok, argv[2] if len(argv) > 2 else "son")
    sd, bias = mt_to_sd(params_oku(items))
    print(f"[mt2jif] adım {n}: {len(sd)} tensör, {sum(v.size for v in sd.values())/1e6:.1f}M param, bias {'var' if bias is not None else 'YOK'}", flush=True)
    if out.endswith(".pt"):
        import torch
        torch.save({"sd": {k: torch.from_numpy(v) for k, v in sd.items()},
                    "bias": torch.from_numpy(bias if bias is not None else np.zeros(sd["lm_head.weight"].shape[0], np.float32)),
                    "adim": n}, out)
    else:
        np.savez(out, adim=n, bias=bias if bias is not None else np.zeros(0), **{k.replace(".", "/"): v for k, v in sd.items()})
    if hf_args:
        src, dst = hf_args
        from safetensors.numpy import save_file
        os.makedirs(dst, exist_ok=True)
        for f in os.listdir(src):
            if not f.endswith(".safetensors") and os.path.isfile(os.path.join(src, f)):
                shutil.copy(os.path.join(src, f), dst)
        save_file(sd_to_hf(sd), os.path.join(dst, "model.safetensors"))
        if bias is not None:
            np.save(os.path.join(dst, "logit_bias.npy"), bias.astype(np.float32))
    print("[mt2jif] tamam", out, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
