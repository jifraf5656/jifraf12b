#!/usr/bin/env python3
"""reap_qwen3.py doğrulaması: küçük, rastgele bir Qwen3-MoE (transformers) üzerinde.
1) 'tam' yapı bpb'si = transformers modelinin aynı pencere düzeniyle bpb'si (eq0.kayan_olc mantığı)
2) maskeli K bpb'si = --kaydet ile yazılan fiziksel budanmış checkpoint'in transformers'ta bpb'si
3) REAP puanları = transformers'ın kendi ara durumlarından bağımsız hesap
4) Uzman başına (hub) düzeni ve transformers v5 birleşik düzeni aynı sonucu verir
Kullanım: python test_reap.py  (internet gerekmez)
"""
from __future__ import annotations

import json
import math
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reap_qwen3 as R  # noqa: E402

KELIME = ("ev okul kitap deniz güneş yol araba çocuk anne baba şehir köy dağ ağaç su ekmek çay kahve masa kapı "
          "pencere bilgisayar dil tarih bilim sanat müzik oyun spor iş para zaman gün gece sabah akşam yıl ay "
          "büyük küçük güzel yeni eski hızlı yavaş sıcak soğuk İstanbul Ankara İzmir ılık ışık iğne öğrenci ").split()


def metin(rng, n):
    return " ".join(rng.choice(KELIME) for _ in range(n)) + "."


def kur(tmp: Path, birlesik: bool):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders
    from transformers import PreTrainedTokenizerFast, Qwen3MoeConfig, Qwen3MoeForCausalLM
    rng = random.Random(0)
    eg = [metin(rng, 400) for _ in range(30)]
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tk.train_from_iterator(eg, trainers.BpeTrainer(vocab_size=400, special_tokens=["<|endoftext|>"],
                                                    initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|endoftext|>")
    md = tmp / ("model_v5" if birlesik else "model_hub")
    tok.save_pretrained(md)
    torch.manual_seed(0)
    cfg = Qwen3MoeConfig(vocab_size=len(tok), hidden_size=64, num_hidden_layers=3, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=16, intermediate_size=96, moe_intermediate_size=32,
                         num_experts=16, num_experts_per_tok=4, norm_topk_prob=True, mlp_only_layers=[1],
                         decoder_sparse_step=1, tie_word_embeddings=False, rms_norm_eps=1e-6,
                         max_position_embeddings=512, rope_theta=10000.0)
    m = Qwen3MoeForCausalLM(cfg).float().eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "norm" not in n:
                p.normal_(0, 0.08)
            else:
                p.uniform_(0.8, 1.2)
    sd = {k: v.contiguous() for k, v in m.state_dict().items()}
    if not birlesik:   # hub düzenine çevir
        yeni = {}
        for k, v in sd.items():
            if k.endswith("mlp.experts.gate_up_proj"):
                p = k[: -len("gate_up_proj")]
                I = v.shape[1] // 2
                for e in range(v.shape[0]):
                    yeni[f"{p}{e}.gate_proj.weight"] = v[e, :I].contiguous()
                    yeni[f"{p}{e}.up_proj.weight"] = v[e, I:].contiguous()
            elif k.endswith("mlp.experts.down_proj"):
                p = k[: -len("down_proj")]
                for e in range(v.shape[0]):
                    yeni[f"{p}{e}.down_proj.weight"] = v[e].contiguous()
            else:
                yeni[k] = v
        sd = yeni
    from safetensors.torch import save_file
    isim = sorted(sd)
    parcalar = [isim[: len(isim) // 3], isim[len(isim) // 3: 2 * len(isim) // 3], isim[2 * len(isim) // 3:]]
    harita = {}
    for j, ps in enumerate(parcalar):
        ad = f"model-{j + 1:05d}-of-00003.safetensors"
        save_file({k: sd[k] for k in ps}, str(md / ad), metadata={"format": "pt"})
        harita.update({k: ad for k in ps})
    (md / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": harita}))
    hc = cfg.to_dict()
    (md / "config.json").write_text(json.dumps(hc, indent=1))
    rng = random.Random(1)
    ev = tmp / "eval.jsonl"
    ev.write_text("\n".join(json.dumps({"text": metin(rng, rng.randint(20, 120)), "kaynak": rng.choice("ab")},
                                       ensure_ascii=False) for _ in range(12)) + "\n")
    kb = tmp / "kalib.jsonl"
    kal = [metin(rng, 200) for _ in range(20)]
    kal.insert(0, metin(rng, 30) + " " + json.loads(ev.read_text().splitlines()[0])["text"] + " " + metin(rng, 200))  # sızıntı: atılmalı
    kb.write_text("\n".join(json.dumps({"text": t}, ensure_ascii=False) for t in kal) + "\n")
    return m, tok, md, ev, kb


def ref_bpb(m, tok, ev: Path, pencere, adim):
    docs = [json.loads(l)["text"] for l in ev.read_text().splitlines() if l.strip()]
    ids = [tok(t, add_special_tokens=False)["input_ids"] for t in docs]
    sep = tok.convert_tokens_to_ids("<|endoftext|>")
    akis, belge, pen = R.eval_pencereleri(ids, sep, pencere, adim)
    nll = np.zeros(len(docs))
    with torch.no_grad():
        for s, e, sb in pen:
            lg = m(torch.from_numpy(akis[s:e])[None]).logits[0].float()
            pos = np.arange(s + sb, e)
            ok = belge[pos + 1] >= 0
            l = F.cross_entropy(lg[sb:][torch.from_numpy(ok)], torch.from_numpy(akis[pos + 1][ok]),
                                reduction="none").numpy()
            np.add.at(nll, belge[pos + 1][ok], l)
    return float(nll.sum() / math.log(2) / sum(len(t.encode()) for t in docs))


def ref_reap(m, tok, kb: Path, ev: Path, a):
    """transformers'ın kendi ara durumlarıyla REAP puanı (kalibrasyon blokları betikteki gibi kurulur)."""
    docs = [json.loads(l)["text"] for l in ev.read_text().splitlines() if l.strip()]
    ng = set().union(*[R.ngram_kumesi(t) for t in docs])
    sep = tok.convert_tokens_to_ids("<|endoftext|>")
    bloklar, _ = R.kalib_metinleri(a, ng, tok, sep)
    x = torch.tensor(bloklar)
    yakala = {}
    hs = []
    for i, L in enumerate(m.model.layers):
        if hasattr(L.mlp, "gate"):
            hs.append(L.mlp.register_forward_hook(lambda mod, inp, out, i=i: yakala.__setitem__(i, inp[0].detach())))
    with torch.no_grad():
        m(x)
    for h in hs:
        h.remove()
    puan = {}
    for i, h in yakala.items():
        mlp = m.model.layers[i].mlp
        h2 = h.reshape(-1, h.shape[-1])
        _, w, idx = mlp.gate(h2)
        E = mlp.experts.num_experts
        gn = np.zeros(E); say = np.zeros(E)
        for e in range(E):
            tk, sl = torch.where(idx == e)
            if len(tk) == 0:
                continue
            g_, u_ = F.linear(h2[tk], mlp.experts.gate_up_proj[e]).chunk(2, -1)
            y = F.linear(F.silu(g_) * u_, mlp.experts.down_proj[e])
            gn[e] = float((w[tk, sl].float() * y.float().norm(dim=-1)).sum()); say[e] = len(tk)
        puan[i] = np.where(say > 0, gn / np.maximum(say, 1), 0.0)
    return puan


def main():
    from transformers import Qwen3MoeForCausalLM
    ok = True
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        sonuclar = {}
        for birlesik in (False, True):
            m, tok, md, ev, kb = kur(tmp, birlesik)
            out = tmp / ("out_v5" if birlesik else "out_hub")
            a = R.arg_ayristir(["--yerel", str(md), "--eval", str(ev), "--kalib", str(kb), "--kalib-blok", "6",
                                "--kalib-uzunluk", "96", "--kalib-min-karakter", "50", "--uzman", "8,6,4",
                                "--pencere", "64", "--adim", "32", "--dtype", "fp32", "--cihaz", "cpu",
                                "--kaydet", "6", "--out", str(out)])
            oz = R.calistir(a)
            sonuclar[birlesik] = oz
            tam = ref_bpb(m, tok, ev, 64, 32)
            b16 = oz["sonuc"]["16"]["bpb"]
            print(f"[test] {'v5' if birlesik else 'hub'} tam: betik {b16:.6f} | transformers {tam:.6f}")
            ok &= abs(b16 - tam) < 1e-4
            mp = Qwen3MoeForCausalLM.from_pretrained(str(out / "budanmis_6"), dtype=torch.float32).eval()
            assert getattr(mp.config, "num_local_experts", None) == 6 or getattr(mp.config, "num_experts", None) == 6
            b6 = ref_bpb(mp, tok, ev, 64, 32)
            print(f"[test] K=6: betik (maske) {oz['sonuc']['6']['bpb']:.6f} | budanmış checkpoint {b6:.6f}")
            ok &= abs(oz["sonuc"]["6"]["bpb"] - b6) < 1e-4
            puan = json.loads((out / "reap_puanlari.json").read_text())
            ref = ref_reap(m, tok, kb, ev, a)
            for i, S in ref.items():
                d = np.abs(np.array(puan[str(i)]["reap"]) - S).max()
                print(f"[test] katman {i} REAP puanı en büyük fark {d:.2e}")
                ok &= d < 1e-4
            ok &= oz["kalibrasyon"]["sizinti_nedeniyle_atilan"] == 1
            print("[test] sızıntı nedeniyle atılan kalibrasyon belgesi:", oz["kalibrasyon"]["sizinti_nedeniyle_atilan"])
            ok &= oz["sonuc"]["4"]["bpb"] != oz["sonuc"]["16"]["bpb"]
        for K in ("16", "8", "6", "4"):
            ok &= abs(sonuclar[True]["sonuc"][K]["bpb"] - sonuclar[False]["sonuc"][K]["bpb"]) < 1e-5
    print("[test] SONUÇ:", "GEÇTİ" if ok else "KALDI")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
