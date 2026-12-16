"""HF Qwen3 (yoğun; bağsız lm_head) -> MaxText params-only orbax ckpt (scan_layers=true, katman ekseni 1).
Kullanım: python hf2mt.py HF_DIR OUT_DIR [BIAS.npy]  -> OUT_DIR/0/items ; MaxText'te load_parameters_path=OUT_DIR/0/items
BIAS verilirse logits_dense/bias yazılır (MaxText'te logits_dense use_bias=True yaması gerekir; bkz. TPU defteri)."""
import sys, json, glob, os, numpy as np
from safetensors.numpy import load_file
import orbax.checkpoint as ocp
hf, out = sys.argv[1], sys.argv[2]
bias = np.load(sys.argv[3]).astype(np.float32).reshape(-1) if len(sys.argv) > 3 else None
c = json.load(open(os.path.join(hf, "config.json")))
W = {}
for f in sorted(glob.glob(os.path.join(hf, "*.safetensors"))):
    W.update(load_file(f))
W = {k: np.asarray(v, dtype=np.float32) for k, v in W.items()}  # bf16 safetensors numpy'de ml_dtypes olarak gelir
L, D, H, KV, hd = c["num_hidden_layers"], c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
g = lambda i, n: W[f"model.layers.{i}.{n}"]
st = lambda fn: np.stack([fn(i) for i in range(L)], axis=1)
lm = W["lm_head.weight"] if "lm_head.weight" in W else W["model.embed_tokens.weight"]
dec = {
    "decoder_norm": {"scale": W["model.norm.weight"]},
    "logits_dense": {"kernel": lm.T.copy()},
    "layers": {
        "mlp": {"wi_0": {"kernel": st(lambda i: g(i, "mlp.gate_proj.weight").T)},
                "wi_1": {"kernel": st(lambda i: g(i, "mlp.up_proj.weight").T)},
                "wo": {"kernel": st(lambda i: g(i, "mlp.down_proj.weight").T)}},
        "pre_self_attention_layer_norm": {"scale": st(lambda i: g(i, "input_layernorm.weight"))},
        "post_self_attention_layer_norm": {"scale": st(lambda i: g(i, "post_attention_layernorm.weight"))},
        "self_attention": {
            "query": {"kernel": st(lambda i: g(i, "self_attn.q_proj.weight").T.reshape(D, H, hd))},
            "key": {"kernel": st(lambda i: g(i, "self_attn.k_proj.weight").T.reshape(D, KV, hd))},
            "value": {"kernel": st(lambda i: g(i, "self_attn.v_proj.weight").T.reshape(D, KV, hd))},
            "out": {"kernel": st(lambda i: g(i, "self_attn.o_proj.weight").T.reshape(H, hd, D))},
            "query_norm": {"scale": st(lambda i: g(i, "self_attn.q_norm.weight"))},
            "key_norm": {"scale": st(lambda i: g(i, "self_attn.k_norm.weight"))},
        },
    },
}
if bias is not None:
    assert bias.shape == (lm.shape[0],), (bias.shape, lm.shape)
    dec["logits_dense"]["bias"] = bias
    print("logit bias eklendi |max|", float(np.abs(bias).max()))
tree = {"params": {"params": {"decoder": dec, "token_embedder": {"embedding": W["model.embed_tokens.weight"]}}}}
mgr = ocp.CheckpointManager(os.path.abspath(out), item_names=("items",))
mgr.save(0, args=ocp.args.Composite(items=ocp.args.PyTreeSave(tree)))
mgr.wait_until_finished()
print("tamam", sum(v.size for v in W.values()) / 1e6, "M param")
