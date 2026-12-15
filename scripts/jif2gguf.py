"""JIFRAF (JifrafLM) -> llama.cpp GGUF dönüştürücüsü; W3A8_H (3 bit, grup 128, Hadamard-128, A8) nicemli ağırlıklar.

Biçim: llama.cpp'ye bu dalın yamasıyla (llama_cpp/llama-cpp-jifraf-w3h128.patch) eklenen iki ggml türü.
  Q3_H128 (id 160): 128 ağırlıklık blok = fp16 ölçek d + int16 sıfır noktası z + 128 x 3 bit kod; w = (q - z) * d.
                    Ağırlık, giriş ekseninde blok-köşegen ortonormal Walsh-Hadamard (128) ile döndürülmüş olarak saklanır:
                    döndürme ağırlığa gömülüdür (W H).
  Q8_H128 (id 161): Q3_H128 matmul'unun aktivasyon türü. Çalışma sırasında her satır aynı Hadamard-128 ile döndürülür ve
                    satır başına absmax ile int8'e nicemlenir (nicem2b.a_nicem). Yani aktivasyon döndürmesi ve A8
                    llama.cpp içinde, matmul girdisi hazırlanırken uygulanır.
Gömme, lm_head, router, seçim biası, normlar ve çıkış logit biası tam duyarlık (varsayılan F32) kalır, PyTorch ile aynı.

Mimari: llama.cpp'de "jifraf" (yine aynı yama): Qwen3 dikkati (GQA, kafa başı QK-RMSNorm, NEOX RoPE), SwiGLU,
baştaki n_dense_layers yoğun katman, sonra ince taneli MoE (sigmoid skor, skor + expert_bias ile top-k seçimi, kapılar
seçilen skorların toplamına bölünür, isteğe bağlı her token için çalışan ortak uzman), isteğe bağlı çıkış logit biası.

Girdi (--ckpt): torch.save({"cfg": dataclasses.asdict(cfg), "sd": nicemli_model.state_dict(), "logit_bias": tensor|None})
  - nicem_gptq.QLinG (GPTQ, GPTQ+QAT): w, s, z tamponlarından tam sayı kodlar geri kurulur ve (q - z) * s == w bit bit
    doğrulanır.
  - nicem_moe.QBank (MoE uzman bankası): w1/w3/w2 + s1/z1/s3/z3/s2/z2 (bu dalda eklendi).
  - --rtn: tam duyarlıklı model verilirse RTN W3A8_H burada uygulanır (nicem2b.w_nicem ile aynı seçim).
Ölçek fp16'ya yuvarlanır (llama.cpp blok biçimi). Etkisi: dogrulama raporunda ayrıca ölçülür.

Sentetik kip (--sentetik yogun2b|moe2b|twin2b): gerçek boyutlarda rastgele kodlu GGUF; yalnız hız/bellek ölçümü için.

Kullanım:
  python scripts/jif2gguf.py --llama-cpp ~/llama.cpp --ckpt nicemli.pt --cikis model.gguf
  python scripts/jif2gguf.py --llama-cpp ~/llama.cpp --sentetik yogun2b --cikis sentetik.gguf
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

QK = 128
KIRP = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7)


def gguf_yukle(llama_cpp: str | None):
    if llama_cpp:
        sys.path.insert(0, str(Path(llama_cpp) / "gguf-py"))
    import gguf
    if not hasattr(gguf.GGMLQuantizationType, "Q3_H128"):
        sys.exit("gguf-py'de Q3_H128 yok: --llama-cpp ile yamalı llama.cpp dizinini verin")
    return gguf


# --------------------------------------------------------------------------------------------- nicem yardımcıları
def fwht(x: torch.Tensor, blok: int = QK) -> torch.Tensor:
    """nicem2b.fwht ile aynı (son eksende blok-köşegen ortonormal Walsh-Hadamard)."""
    sh = x.shape
    n = sh[-1]
    y = x.reshape(-1, n // blok, blok).clone()
    h = 1
    while h < blok:
        y = y.view(-1, n // blok, blok // (2 * h), 2, h)
        a, b = y[..., 0, :], y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2)
        h *= 2
    return y.reshape(sh) / math.sqrt(blok)


def rtn_izgara(W: torch.Tensor, bit: int = 3):
    """nicem_gptq.grup_param_tum ile aynı: döndürülmüş W (o, n) -> S, Z (o, G, 1)."""
    o, n = W.shape
    g = W.reshape(o, n // QK, QK)
    q = 2 ** bit - 1
    mn0, mx0 = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    bs = bz = be = None
    for c in KIRP:
        mn, mx = mn0 * c, mx0 * c
        s = ((mx - mn) / q).clamp_min(1e-8)
        z = torch.round(-mn / s)
        r = (torch.clamp(torch.round(g / s) + z, 0, q) - z) * s
        e = ((r - g) ** 2).sum(-1, keepdim=True)
        if bs is None:
            bs, bz, be = s, z, e
        else:
            m = e < be
            bs, bz, be = torch.where(m, s, bs), torch.where(m, z, bz), torch.where(m, e, be)
    return bs, bz


def kodlari_kur(Wq: torch.Tensor, S: torch.Tensor, Z: torch.Tensor, ad: str, bit: int = 3, kesin: bool = True):
    """Çözülmüş nicem ağırlık Wq (o, n) = (q - z) * s -> q (o, n) uint8. (q - z) * s == Wq bit bit denetlenir."""
    o, n = Wq.shape
    G = n // QK
    S, Z = S.reshape(o, G, 1).float(), Z.reshape(o, G, 1).float()
    g = Wq.float().reshape(o, G, QK)
    q = torch.clamp(torch.round(g / S) + Z, 0, 2 ** bit - 1)
    geri = (q - Z) * S
    if kesin and not torch.equal(geri, g):
        fark = (geri - g).abs().max().item()
        raise ValueError(f"{ad}: (q - z) * s ağırlığı bit bit vermiyor (en büyük fark {fark:.3e}); "
                         "ağırlık ızgarayla tutarsız (QAT sonrası s/z güncellenmemiş olabilir)")
    return q.reshape(o, n).to(torch.uint8)


def q3_paketle(q: np.ndarray, S: np.ndarray, Z: np.ndarray, sayac: dict) -> np.ndarray:
    """q (o, n) uint8 0..7, S/Z (o, G) -> (o, G*52) uint8 Q3_H128 baytları.
    Eleman i: alt 2 bit ql[i % 32] içinde 2*(i // 32). bitte, üst bit qh[i % 16] içinde (i // 16). bitte."""
    o, n = q.shape
    G = n // QK
    qb = q.reshape(o, G, QK).astype(np.uint8)
    lo = qb & 3
    hi = (qb >> 2) & 1
    ql = np.zeros((o, G, 32), np.uint8)
    for c in range(4):
        ql |= (lo[..., c * 32:(c + 1) * 32] << (2 * c)).astype(np.uint8)
    qh = np.zeros((o, G, 16), np.uint8)
    for t in range(8):
        qh |= (hi[..., t * 16:(t + 1) * 16] << t).astype(np.uint8)
    d16 = S.astype(np.float32).astype(np.float16)
    z = np.rint(Z).astype(np.int64)
    tasma = (z < -32768) | (z > 32767)
    if tasma.any():
        sayac["z_tasma"] = sayac.get("z_tasma", 0) + int(tasma.sum())
        z = np.clip(z, -32768, 32767)
    sayac["d16_sifir"] = sayac.get("d16_sifir", 0) + int(((d16 == 0) & (S != 0)).sum())
    out = np.empty((o, G, 52), np.uint8)
    out[..., 0:2] = d16.view(np.uint8).reshape(o, G, 2)
    out[..., 2:4] = z.astype("<i2").view(np.uint8).reshape(o, G, 2)
    out[..., 4:36] = ql
    out[..., 36:52] = qh
    return out.reshape(o, G * 52)


# --------------------------------------------------------------------------------------------- tensör toplama
class Donusturucu:
    def __init__(self, gguf, sd: dict, cfg: dict, rtn: bool, fp_tip: str):
        self.gguf, self.sd, self.cfg, self.rtn, self.fp_tip = gguf, sd, cfg, rtn, fp_tip
        self.sayac = {"q3_tensor": 0, "q3_param": 0, "fp_param": 0}

    def fp(self, t: torch.Tensor) -> np.ndarray:
        a = t.detach().float().cpu().numpy()
        self.sayac["fp_param"] += a.size
        return a.astype(np.float16) if self.fp_tip == "f16" and a.ndim > 1 else a

    def _q3(self, q: torch.Tensor, S: torch.Tensor, Z: torch.Tensor):
        o, n = q.shape
        self.sayac["q3_tensor"] += 1
        self.sayac["q3_param"] += o * n
        return q3_paketle(q.numpy(), S.reshape(o, -1).numpy(), Z.reshape(o, -1).numpy(), self.sayac)

    def rastgele(self, o: int, n: int, E: int | None = None) -> np.ndarray:
        """Sentetik kip: geçerli yapıda rastgele Q3_H128 baytları (d = 0.01, z = 4, kodlar rastgele)."""
        g = getattr(self, "_rng", None) or np.random.default_rng(0)
        self._rng = g
        G = n // QK
        sh = (o, G) if E is None else (E, o, G)
        out = g.integers(0, 256, size=sh + (52,), dtype=np.uint8)
        out[..., 0:2] = np.full(sh, 0.01, np.float16).view(np.uint8).reshape(sh + (2,))
        out[..., 2:4] = np.full(sh, 4, "<i2").view(np.uint8).reshape(sh + (2,))
        self.sayac["q3_tensor"] += 1
        self.sayac["q3_param"] += (E or 1) * o * n
        return out.reshape(sh[:-1] + (G * 52,))

    def lineer(self, on: str):
        """on: 'blocks.0.attn.wq' -> (veri, ham_tür|None). Linear düzeni (çıkış, giriş)."""
        sd = self.sd
        if on + ".rq" in sd:                                             # sentetik
            o, n = sd[on + ".rq"]
            return self.rastgele(o, n), self.gguf.GGMLQuantizationType.Q3_H128
        if on + ".w" in sd and on + ".s" in sd:                       # QLinG (GPTQ / QAT)
            w, s, z = sd[on + ".w"], sd[on + ".s"], sd[on + ".z"]
            assert w.shape[1] % QK == 0, (on, w.shape)
            q = kodlari_kur(w, s, z, on)
            return self._q3(q, s, z), self.gguf.GGMLQuantizationType.Q3_H128
        if on + ".w" in sd:
            raise ValueError(f"{on}: ızgarasız nicem ağırlık (nicem2b.QLin). GPTQ/QAT çıktısı (QLinG) ya da tam duyarlık + --rtn verin")
        W = sd[on + ".weight"].float()
        if self.rtn:
            Wr = fwht(W)
            S, Z = rtn_izgara(Wr)
            q = torch.clamp(torch.round(Wr.reshape(W.shape[0], -1, QK) / S) + Z, 0, 7).reshape(W.shape).to(torch.uint8)
            return self._q3(q, S, Z), self.gguf.GGMLQuantizationType.Q3_H128
        return self.fp(W), None

    def banka(self, on: str):
        """on: 'blocks.i.ffn.experts' -> {1,3,2: (veri, tür)} Linear düzeninde (E, çıkış, giriş)."""
        sd = self.sd
        out = {}
        if on + ".rq1" in sd:                                            # sentetik
            for k in ("1", "3", "2"):
                E, o, n = sd[on + ".rq" + k]
                out[k] = (self.rastgele(o, n, E), self.gguf.GGMLQuantizationType.Q3_H128)
            return out
        if on + ".s1" in sd:                                             # QBank
            if on + ".nic" in sd and not bool(sd[on + ".nic"].all()):
                raise ValueError(f"{on}: bazı uzmanlar nicemlenmemiş (nic=False); tek GGUF tensöründe karışık tür yok")
            for k in ("1", "3", "2"):
                W, S, Z = sd[on + ".w" + k], sd[on + ".s" + k], sd[on + ".z" + k]
                E = W.shape[0]
                parca = [self._q3(kodlari_kur(W[e], S[e], Z[e], f"{on}.w{k}[{e}]"), S[e], Z[e]) for e in range(E)]
                out[k] = (np.stack(parca), self.gguf.GGMLQuantizationType.Q3_H128)
            return out
        # tam duyarlık ExpertBank: w1/w3 (E, D, H), w2 (E, H, D) -> Linear düzeni
        for k in ("1", "3", "2"):
            W = sd[on + ".w" + k].float().transpose(1, 2).contiguous()
            if self.rtn:
                parca = []
                for e in range(W.shape[0]):
                    Wr = fwht(W[e])
                    S, Z = rtn_izgara(Wr)
                    q = torch.clamp(torch.round(Wr.reshape(Wr.shape[0], -1, QK) / S) + Z, 0, 7).reshape(Wr.shape).to(torch.uint8)
                    parca.append(self._q3(q, S, Z))
                out[k] = (np.stack(parca), self.gguf.GGMLQuantizationType.Q3_H128)
            else:
                out[k] = (self.fp(W), None)
        return out


def yaz(gguf, cikis: Path, cfg: dict, sd: dict, logit_bias=None, rtn=False, fp_tip="f32", gating="sigmoid",
        spm: str | None = None, ad: str = "JIFRAF") -> dict:
    c = cfg
    L, D = c["n_layers"], c["d_model"]
    nd = min(c["n_dense_layers"], L)
    moe = nd < L
    V = sd["embed.weight"].shape[0]
    w = gguf.GGUFWriter(str(cikis), "jifraf")
    w.add_name(ad)
    w.add_context_length(int(c.get("max_seq_len", 4096)))
    w.add_embedding_length(D)
    w.add_block_count(L)
    w.add_feed_forward_length(int(c["d_dense_ffn"]))
    w.add_head_count(int(c["n_q_heads"]))
    w.add_head_count_kv(int(c["n_kv_heads"]))
    w.add_key_length(int(c["head_dim"]))
    w.add_value_length(int(c["head_dim"]))
    w.add_rope_dimension_count(int(c["head_dim"]))
    w.add_rope_freq_base(float(c["rope_theta"]))
    w.add_layer_norm_rms_eps(1e-6)
    w.add_vocab_size(V)
    w.add_file_type(160)                                  # LLAMA_FTYPE_MOSTLY_Q3_H128
    if moe:
        w.add_expert_count(int(c["n_experts"]))
        w.add_expert_used_count(int(c["top_k"]))
        w.add_expert_feed_forward_length(int(c["d_expert"]))
        w.add_leading_dense_block_count(nd)
        w.add_expert_shared_feed_forward_length(int(c.get("d_shared", 0)))
        w.add_expert_weights_norm(True)
        w.add_expert_weights_scale(1.0)
        w.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID if gating == "sigmoid" else gguf.ExpertGatingFuncType.SOFTMAX)
    else:
        w.add_leading_dense_block_count(L)
    w.add_string("jifraf.quant.format", "W3A8_H: q3_h128 weights (group 128, Hadamard-128 folded into weights), "
                 "q8_h128 activations (Hadamard-128 + per-row int8 at run time)")

    # sözlük
    if spm:
        sozluk_spm(gguf, w, spm, V)
    else:
        w.add_tokenizer_model("none")

    dn = Donusturucu(gguf, sd, c, rtn, fp_tip)

    def ekle(ad_, veri, tur=None):
        if tur is None:
            w.add_tensor(ad_, veri)
        else:
            w.add_tensor(ad_, veri, raw_dtype=tur)

    ekle("token_embd.weight", dn.fp(sd["embed.weight"]))
    ekle("output_norm.weight", dn.fp(sd["final_norm.weight"]))
    if not c.get("tie_embeddings", False):
        ekle("output.weight", dn.fp(sd["lm_head.weight"]))
    if logit_bias is not None:
        ekle("output.bias", dn.fp(torch.as_tensor(logit_bias).reshape(-1)))
    for i in range(L):
        b = f"blocks.{i}"
        ekle(f"blk.{i}.attn_norm.weight", dn.fp(sd[b + ".n1.weight"]))
        ekle(f"blk.{i}.ffn_norm.weight", dn.fp(sd[b + ".n2.weight"]))
        ekle(f"blk.{i}.attn_q_norm.weight", dn.fp(sd[b + ".attn.q_norm.weight"]))
        ekle(f"blk.{i}.attn_k_norm.weight", dn.fp(sd[b + ".attn.k_norm.weight"]))
        for src, dst in (("wq", "attn_q"), ("wk", "attn_k"), ("wv", "attn_v"), ("wo", "attn_output")):
            ekle(f"blk.{i}.{dst}.weight", *dn.lineer(f"{b}.attn.{src}"))
        if i < nd:
            for src, dst in (("w1", "ffn_gate"), ("w3", "ffn_up"), ("w2", "ffn_down")):
                ekle(f"blk.{i}.{dst}.weight", *dn.lineer(f"{b}.ffn.{src}"))
            continue
        ekle(f"blk.{i}.ffn_gate_inp.weight", dn.fp(sd[b + ".ffn.router.weight"]))
        eb = sd[b + ".ffn.expert_bias"]
        if eb.dim() != 1:
            raise ValueError(f"{b}: döngülü katman (ziyaret başına bias) dışa aktarılmaz")
        ekle(f"blk.{i}.exp_probs_b.bias", dn.fp(eb))
        bk = dn.banka(f"{b}.ffn.experts")
        for k, dst in (("1", "ffn_gate_exps"), ("3", "ffn_up_exps"), ("2", "ffn_down_exps")):
            ekle(f"blk.{i}.{dst}.weight", *bk[k])
        if int(c.get("d_shared", 0)) > 0:
            for src, dst in (("w1", "ffn_gate_shexp"), ("w3", "ffn_up_shexp"), ("w2", "ffn_down_shexp")):
                ekle(f"blk.{i}.{dst}.weight", *dn.lineer(f"{b}.ffn.shared.{src}"))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    st = dict(dn.sayac)
    st["bayt"] = cikis.stat().st_size
    st["q3_bpw"] = round(52 * 8 / 128, 3)
    return st


def sozluk_spm(gguf, w, yol: str, V: int):
    """SentencePiece (eq1a.Kodlayici ile aynı .model) -> llama tipi sözlük. 64k JIFRAF sözlüğü için."""
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=yol)
    n = sp.get_piece_size()
    toks, skor, tip = [], [], []
    for i in range(V):
        if i < n:
            p = sp.id_to_piece(i)
            toks.append(p.encode("utf-8"))
            skor.append(sp.get_score(i))
            if sp.is_unknown(i):
                tip.append(gguf.TokenType.UNKNOWN)
            elif sp.is_control(i):
                tip.append(gguf.TokenType.CONTROL)
            elif sp.is_unused(i):
                tip.append(gguf.TokenType.UNUSED)
            elif sp.is_byte(i):
                tip.append(gguf.TokenType.BYTE)
            else:
                tip.append(gguf.TokenType.NORMAL)
        else:
            toks.append(f"[PAD{i}]".encode()); skor.append(-1e4); tip.append(gguf.TokenType.UNUSED)
    w.add_tokenizer_model("llama")
    w.add_tokenizer_pre("default")
    w.add_token_list(toks)
    w.add_token_scores(skor)
    w.add_token_types(tip)
    if sp.bos_id() >= 0:
        w.add_bos_token_id(sp.bos_id())
    if sp.eos_id() >= 0:
        w.add_eos_token_id(sp.eos_id())
    if sp.unk_id() >= 0:
        w.add_unk_token_id(sp.unk_id())
    w.add_add_bos_token(False)


# --------------------------------------------------------------------------------------------- sentetik (hız/bellek)
SENTETIK = {
    # faz 1 JIFRAF-2B (Qwen3-0.6B gövdesi, 64k sözlük, bağsız)
    "yogun2b": dict(n_layers=28, d_model=1024, n_dense_layers=28, n_q_heads=16, n_kv_heads=8, head_dim=128,
                    d_dense_ffn=3072, n_experts=0, top_k=0, d_expert=0, d_shared=0, rope_theta=1_000_000.0,
                    vocab_size=64000, tie_embeddings=False, max_seq_len=4096),
    # faz 2 MoE planı (raporlar/faz2_moe_plan.md): 64 uzman x 384, top-8, ortak uzman yok
    "moe2b": dict(n_layers=28, d_model=1024, n_dense_layers=0, n_q_heads=16, n_kv_heads=8, head_dim=128,
                  d_dense_ffn=3072, n_experts=64, top_k=8, d_expert=384, d_shared=0, rope_theta=1_000_000.0,
                  vocab_size=64000, tie_embeddings=False, max_seq_len=4096),
    # config.py twin2b
    "twin2b": dict(n_layers=20, d_model=1280, n_dense_layers=3, n_q_heads=10, n_kv_heads=2, head_dim=128,
                   d_dense_ffn=5120, n_experts=64, top_k=4, d_expert=512, d_shared=1024, rope_theta=500_000.0,
                   vocab_size=64000, tie_embeddings=False, max_seq_len=4096),
}


def sentetik_sd(c: dict, tohum: int = 0) -> dict:
    """Gerçek boyutlarda sentetik model: nicem lineerler yalnız boyut olarak ('rq'), baytlar yazılırken rastgele üretilir
    (kodlar rastgele; çıktı anlamsız, yalnız hız/bellek). fp tensörler (gömme, lm_head, router) rastgele."""
    g = torch.Generator().manual_seed(tohum)
    D, V, hd = c["d_model"], c["vocab_size"], c["head_dim"]

    def ql(o, n):
        return {"rq": (o, n)}

    sd = {"embed.weight": torch.randn(V, D, generator=g) * 0.02, "final_norm.weight": torch.ones(D),
          "lm_head.weight": torch.randn(V, D, generator=g) * 0.02}
    for i in range(c["n_layers"]):
        b = f"blocks.{i}"
        sd[b + ".n1.weight"] = torch.ones(D); sd[b + ".n2.weight"] = torch.ones(D)
        sd[b + ".attn.q_norm.weight"] = torch.ones(hd); sd[b + ".attn.k_norm.weight"] = torch.ones(hd)
        for k, (o, n) in {"wq": (c["n_q_heads"] * hd, D), "wk": (c["n_kv_heads"] * hd, D), "wv": (c["n_kv_heads"] * hd, D),
                          "wo": (D, c["n_q_heads"] * hd)}.items():
            for t, v in ql(o, n).items():
                sd[f"{b}.attn.{k}.{t}"] = v
        if i < c["n_dense_layers"]:
            F_ = c["d_dense_ffn"]
            for k, (o, n) in {"w1": (F_, D), "w3": (F_, D), "w2": (D, F_)}.items():
                for t, v in ql(o, n).items():
                    sd[f"{b}.ffn.{k}.{t}"] = v
            continue
        E, H = c["n_experts"], c["d_expert"]
        sd[b + ".ffn.router.weight"] = torch.randn(E, D, generator=g) * 0.02
        sd[b + ".ffn.expert_bias"] = torch.zeros(E)
        for k, (o, n) in {"1": (H, D), "3": (H, D), "2": (D, H)}.items():
            sd[f"{b}.ffn.experts.rq{k}"] = (E, o, n)
        if c["d_shared"]:
            Sh = c["d_shared"]
            for k, (o, n) in {"w1": (Sh, D), "w3": (Sh, D), "w2": (D, Sh)}.items():
                for t, v in ql(o, n).items():
                    sd[f"{b}.ffn.shared.{k}.{t}"] = v
    return sd


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--llama-cpp", help="yamalı llama.cpp dizini (gguf-py buradan yüklenir)")
    p.add_argument("--ckpt", type=Path, help="{'cfg', 'sd', 'logit_bias'} torch dosyası")
    p.add_argument("--sentetik", choices=sorted(SENTETIK))
    p.add_argument("--cikis", type=Path, required=True)
    p.add_argument("--rtn", action="store_true", help="tam duyarlıklı ağırlıkları burada RTN W3A8_H ile nicemle")
    p.add_argument("--fp-tip", default="f32", choices=("f32", "f16"), help="gömme/lm_head/router türü")
    p.add_argument("--gating", default="sigmoid", choices=("sigmoid", "softmax"))
    p.add_argument("--spm", help="SentencePiece .model (64k JIFRAF sözlüğü); verilmezse sözlüksüz (token kimlikleri)")
    p.add_argument("--ad", default="JIFRAF")
    a = p.parse_args()
    gguf = gguf_yukle(a.llama_cpp)
    if a.sentetik:
        cfg = SENTETIK[a.sentetik]
        sd = sentetik_sd(cfg)
        lb = None
    else:
        ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        cfg, sd, lb = ck["cfg"], ck["sd"], ck.get("logit_bias")
    st = yaz(gguf, a.cikis, cfg, sd, lb, a.rtn, a.fp_tip, a.gating, a.spm, a.ad)
    print(json.dumps(st, indent=1))


if __name__ == "__main__":
    main()
