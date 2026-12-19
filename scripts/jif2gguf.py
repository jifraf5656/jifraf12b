"""JIFRAF (JifrafLM) ve Qwen3-MoE -> llama.cpp GGUF dönüştürücüsü; W3A8_H (3 bit, grup 128, Hadamard-128, A8) nicemli ağırlıklar.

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

Qwen3-MoE kipi (--hf; Qwen3-30B-A3B ve budanmış hali): llama.cpp'nin kendi "qwen3moe" mimarisine yazar (yama mimari
eklemez): softmax yönlendirme, top-k, seçilen ağırlıklar toplamla normalleştirilir (norm_topk_prob), ortak uzman yok,
q/k RMSNorm, NEOX RoPE. Dikkat ve uzman ağırlıkları RTN W3A8_H (Q3_H128); router (ffn_gate_inp) ve normlar F32;
gömme --gomme-tip (varsayılan q4_k), lm_head --cikis-tip (varsayılan q6_k), 4-8 bit (q4_0/q4_1/q4_k/q5_0/q5_1/q5_k/
q6_k/q8_0) ya da f16/bf16/f32. k-nicem türleri libggml-base ile nicemlenir (llama-quantize ile aynı kod).
  - Budanmış checkpoint (reap_qwen3.py --kaydet 48 çıktısı) doğrudan verilir.
  - Budanmamış checkpoint + --reap reap_puanlari.json --uzman 48: tutulan uzmanlar ve router satırları seçilir;
    bu, REAP'in -inf maskesiyle (softmax yalnız kalan uzmanlar üzerinde) matematiksel olarak aynıdır.
  - --hf-depo Qwen/Qwen3-30B-A3B --sil-parca: parçalar gerektikçe indirilir, işi bitince silinir.
  Sözlük tokenizer.json'dan (BPE, pre "qwen2") yazılır; llama.cpp'nin resmi dönüştürücüsüyle aynı anahtarlar.
Sentetik kip --sentetik qwen3moe48: Qwen3-30B-A3B boyutlarında, katman başına --uzman (48) uzmanlı rastgele GGUF.

Kullanım:
  python scripts/jif2gguf.py --llama-cpp ~/llama.cpp --ckpt nicemli.pt --cikis model.gguf
  python scripts/jif2gguf.py --llama-cpp ~/llama.cpp --hf budanmis_48 --cikis qwen3_48_q3.gguf
  python scripts/jif2gguf.py --llama-cpp ~/llama.cpp --hf /tmp/q3 --hf-depo Qwen/Qwen3-30B-A3B --sil-parca \\
      --reap reap_puanlari.json --uzman 48 --cikis qwen3_48_q3.gguf
  python scripts/jif2gguf.py --llama-cpp ~/llama.cpp --sentetik yogun2b --cikis sentetik.gguf
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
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


# ============================================================================== Qwen3-MoE (HF) -> llama.cpp "qwen3moe"
# Hedef: REAP ile katman başına 48 uzmana budanmış Qwen3-30B-A3B (toplam ≈12B, aktif ≈3B). llama.cpp'nin kendi
# qwen3moe grafiği kullanılır (yeni grafik yok): softmax yönlendirme -> top-k -> seçilen olasılıkların toplamla
# normalleştirilmesi (HF norm_topk_prob=True), SwiGLU uzmanlar, q/k RMSNorm, NEOX RoPE. Budama, router satırlarını ve
# uzmanları tutulan alt kümeye indirger; softmax yalnız tutulan logitler üzerinde alınır, bu da REAP'teki -inf maskesiyle
# aynıdır (budanan uzmanın olasılığı 0, kalanlar aynı oranla ölçeklenir, top-k ve normalleştirme değişmez).
#
# Ağırlık türleri:
#   dikkat q/k/v/o ve uzman gate/up/down  -> Q3_H128 (bf16'dan RTN: Hadamard-128 + grup 128 asimetrik 3 bit, MSE kırpma)
#   token_embd (gömme), output (lm_head)  -> --gomme-tip / --cikis-tip (varsayılan q4_k / q6_k; 4-8 bit)
#   router (ffn_gate_inp), normlar         -> f32
QWEN_TIPLER = ("f32", "f16", "bf16", "q8_0", "q6_k", "q5_k", "q5_0", "q5_1", "q4_k", "q4_0", "q4_1")

# Gerçek Qwen3-30B-A3B config.json'unun ilgili alanları (Hugging Face sayfasındaki dosya); sentetik hız/bellek kipi için.
QWEN3_30B_A3B = dict(model_type="qwen3_moe", architectures=["Qwen3MoeForCausalLM"], num_hidden_layers=48,
                     hidden_size=2048, intermediate_size=6144, moe_intermediate_size=768, num_attention_heads=32,
                     num_key_value_heads=4, head_dim=128, num_experts=128, num_experts_per_tok=8, norm_topk_prob=True,
                     decoder_sparse_step=1, mlp_only_layers=[], rms_norm_eps=1e-6, rope_theta=1_000_000.0,
                     max_position_embeddings=40960, vocab_size=151936, tie_word_embeddings=False,
                     attention_bias=False, hidden_act="silu")


class GgmlNicem:
    """Gömme/lm_head nicemleyicisi. Yamalı llama.cpp derlemesinin libggml-base'i bulunursa llama.cpp'nin kendi
    nicemleyicisi (ggml_quantize_chunk; llama-quantize'ın imatrix'siz kullandığı işlev) çağrılır; k-nicem türleri
    (q4_k, q5_k, q6_k) yalnız bu yolla. Bulunamazsa gguf-py'nin numpy uygulaması (q8_0, q5_0/1, q4_0/1, bf16)."""

    def __init__(self, gguf, llama_cpp: str | None, lib: str | None = None):
        import ctypes
        self.gguf, self.lib = gguf, None
        aday = [Path(lib)] if lib else []
        if llama_cpp and not aday:
            for ad in ("libggml-base.so", "libggml-base.dylib", "ggml-base.dll"):
                aday += sorted((Path(llama_cpp) / "build").rglob(ad))
        for yol in aday:
            if yol.exists():
                L = ctypes.CDLL(str(yol))
                L.ggml_quantize_chunk.restype = ctypes.c_size_t
                L.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                                                  ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
                L.ggml_row_size.restype = ctypes.c_size_t
                L.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
                self.lib, self.lib_yol = L, str(yol)
                break

    def __call__(self, a: np.ndarray, tip: str):
        """a: (satır, n) float -> (veri, ham_tür | None)."""
        g = self.gguf
        a = np.ascontiguousarray(a, dtype=np.float32)
        if tip == "f32":
            return a, None
        if tip == "f16":
            return a.astype(np.float16), None
        qt = g.GGMLQuantizationType[tip.upper()]
        if self.lib is not None and tip != "bf16":
            r, n = a.shape
            rb = int(self.lib.ggml_row_size(int(qt), n))
            out = np.empty((r, rb), np.uint8)
            adim = max(1, (64 << 20) // (n * 4))                     # parça parça (iş parçacığı yok, bellek sınırlı)
            for s in range(0, r, adim):
                e = min(r, s + adim)
                yazilan = self.lib.ggml_quantize_chunk(int(qt), a[s:e].ctypes.data, out[s:e].ctypes.data, 0, e - s, n, None)
                assert yazilan == (e - s) * rb, (tip, yazilan)
            return out, qt
        try:
            return g.quants.quantize(a, qt), qt
        except NotImplementedError:
            sys.exit(f"{tip}: gguf-py'de numpy nicemleyicisi yok; derlenmiş llama.cpp'yi --llama-cpp ile verin "
                     "(build/ altında libggml-base aranır) ya da q8_0/q5_0/q4_0 seçin")


def rtn_q3(W: torch.Tensor):
    """Tam duyarlıklı W (o, n) -> RTN W3A8_H kodları: döndürülmüş ağırlık W H, grup 128 asimetrik 3 bit.
    Dönüş: q (o, n) uint8, S, Z (o, G, 1). Donusturucu.lineer --rtn ile aynı işlem."""
    Wr = fwht(W.float())
    S, Z = rtn_izgara(Wr)
    q = torch.clamp(torch.round(Wr.reshape(W.shape[0], -1, QK) / S) + Z, 0, 7).reshape(W.shape).to(torch.uint8)
    return q, S, Z


class HFOkuyucu:
    """HF safetensors dizini (tek dosya ya da index'li parçalar); tensörler istenince okunur.
    depo verilirse (ör. Qwen/Qwen3-30B-A3B) parçalar gerektikçe huggingface_hub ile `dizin`e indirilir; gereken
    (okunacak tensör adları) ve sil=True ile bir parçadaki gereken tensörlerin hepsi okununca parça silinir
    (tam 30B-A3B ~61 GB; disk tepesi ~2 parça)."""

    YARDIMCI = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
                "merges.txt", "special_tokens_map.json", "added_tokens.json")

    def __init__(self, dizin: Path, depo: str | None = None, sil: bool = False):
        from safetensors import safe_open
        self._ac = safe_open
        self.dizin = Path(dizin)
        self.depo, self.sil = depo, sil
        if depo:
            self.dizin.mkdir(parents=True, exist_ok=True)
            for f in self.YARDIMCI + ("model.safetensors.index.json",):
                try:
                    self._indir(f)
                except Exception as e:                      # yardımcı dosyaların bir kısmı depoda olmayabilir
                    if f in ("config.json", "model.safetensors.index.json"):
                        raise
                    print(f"[jif2gguf] {f} indirilemedi ({type(e).__name__}), atlanıyor", file=sys.stderr)
        idx = self.dizin / "model.safetensors.index.json"
        if idx.exists():
            self.harita = json.loads(idx.read_text())["weight_map"]
        else:
            self.harita = {}
            for f in sorted(self.dizin.glob("*.safetensors")):
                with safe_open(str(f), "pt") as h:
                    self.harita.update({k: f.name for k in h.keys()})
        if not self.harita:
            sys.exit(f"{dizin}: safetensors bulunamadı")
        self.acik: dict = {}
        self.kalan: dict | None = None
        self.biten: set = set()

    def _indir(self, ad: str):
        if (self.dizin / ad).exists():
            return
        yerel = os.environ.get("JIFRAF_HF_YEREL")              # çevrimdışı deneme: depo yerine yerel dizinden kopyala
        if yerel:
            if not (Path(yerel) / ad).exists():
                raise FileNotFoundError(ad)
            shutil.copy(Path(yerel) / ad, self.dizin / ad)
            return
        from huggingface_hub import hf_hub_download
        print(f"[jif2gguf] indiriliyor {self.depo}/{ad}", file=sys.stderr, flush=True)
        hf_hub_download(self.depo, ad, local_dir=str(self.dizin))

    def gereken(self, adlar: set):
        """Okunacak tensörler; sil=True ise her parça, içindeki gereken tensörlerin hepsi okununca silinir."""
        eksik = [a for a in adlar if a not in self.harita]
        if eksik:
            sys.exit(f"checkpoint'te yok: {eksik[:5]}")
        self.kalan = {}
        for a in adlar:
            self.kalan.setdefault(self.harita[a], set()).add(a)

    def var(self, ad: str) -> bool:
        return ad in self.harita

    def al(self, ad: str) -> torch.Tensor:
        p = self.harita[ad]
        if p not in self.acik:
            self.acik = {}                                  # aynı anda tek parça açık
            self._bitenleri_sil()
            if self.depo:
                self._indir(p)
            self.acik = {p: self._ac(str(self.dizin / p), "pt")}
        t = self.acik[p].get_tensor(ad).float()
        if self.kalan is not None and p in self.kalan:
            self.kalan[p].discard(ad)
            if not self.kalan[p]:
                del self.kalan[p]
                self.biten.add(p)                           # başka parça açılınca silinir (aynı ad tekrar okunabilir)
        return t

    def _bitenleri_sil(self):
        if self.sil and self.depo:
            for p in self.biten:
                (self.dizin / p).unlink(missing_ok=True)
                print(f"[jif2gguf] {p} bitti, silindi", file=sys.stderr, flush=True)
        self.biten = set()

    def kapat(self):
        self.acik = {}
        self._bitenleri_sil()


def qwen_okunacak(hc: dict, oku: HFOkuyucu, uzman_sec: dict | None) -> set:
    """yaz_qwen3moe'nun okuyacağı HF tensör adları (parça silme için)."""
    L = hc["num_hidden_layers"]
    Ek = hc.get("num_experts") or hc.get("num_local_experts")
    ad = {"model.embed_tokens.weight", "model.norm.weight"}
    if not hc.get("tie_word_embeddings", False):
        ad.add("lm_head.weight")
    for i in range(L):
        p = f"model.layers.{i}."
        ad |= {p + n for n in ("input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.q_norm.weight",
                               "self_attn.k_norm.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
                               "self_attn.v_proj.weight", "self_attn.o_proj.weight", "mlp.gate.weight")}
        if oku.var(p + "mlp.experts.gate_up_proj"):
            ad |= {p + "mlp.experts.gate_up_proj", p + "mlp.experts.down_proj"}
        else:
            for e in (uzman_sec[i] if uzman_sec else range(Ek)):
                ad |= {p + f"mlp.experts.{e}.{k}_proj.weight" for k in ("gate", "up", "down")}
    return ad


def qwen_hc_denetle(hc: dict) -> dict:
    """config.json -> llama.cpp qwen3moe'nun desteklediği yapı mı? (aksi halde açık hata)."""
    mt = hc.get("model_type")
    if mt != "qwen3_moe":
        sys.exit(f"model_type {mt!r}: yalnız qwen3_moe destekleniyor")
    E = hc.get("num_experts") or hc.get("num_local_experts")
    if hc.get("mlp_only_layers") or hc.get("decoder_sparse_step", 1) != 1:
        sys.exit("yoğun (mlp_only) katmanlı Qwen3-MoE llama.cpp qwen3moe grafiğinde yok")
    if not hc.get("norm_topk_prob", True):
        sys.exit("norm_topk_prob=False: llama.cpp qwen3moe seçilen ağırlıkları her zaman normalleştirir")
    if hc.get("attention_bias", False):
        sys.exit("dikkat bias'ı desteklenmiyor")
    if hc.get("hidden_act", "silu") != "silu":
        sys.exit(f"etkinlik {hc.get('hidden_act')} desteklenmiyor")
    rp = hc.get("rope_scaling") or {}
    if rp and rp.get("rope_type", rp.get("type", "default")) not in ("default", None):
        sys.exit(f"RoPE ölçekleme ({rp}) bu dönüştürücüde yok")
    hd = hc.get("head_dim") or hc["hidden_size"] // hc["num_attention_heads"]
    return dict(L=hc["num_hidden_layers"], D=hc["hidden_size"], E=int(E), k=hc["num_experts_per_tok"],
                ff=hc["moe_intermediate_size"], hq=hc["num_attention_heads"], hkv=hc["num_key_value_heads"], hd=hd,
                V=hc["vocab_size"], tie=hc.get("tie_word_embeddings", False),
                theta=float(hc.get("rope_theta") or (hc.get("rope_parameters") or {}).get("rope_theta") or 1e6))


def sozluk_hf(gguf, w, dizin: Path, V: int, pre: str = "qwen2") -> dict:
    """tokenizer.json (BPE, bayt düzeyi) -> llama.cpp 'gpt2' sözlüğü. convert_hf_to_gguf.py'nin Qwen2/Qwen3 için
    yaptığıyla aynı: kimliğe göre token listesi (boşluklar [PADi], UNUSED), eklenen tokenlardan özel ya da <|...|>
    görünümlü olanlar CONTROL, diğerleri USER_DEFINED; merges, bos/eos/pad ve sohbet şablonu SpecialVocab'dan."""
    tj = json.loads((dizin / "tokenizer.json").read_text(encoding="utf-8"))
    m = tj["model"]
    if m.get("type") != "BPE":
        sys.exit(f"tokenizer.json model türü {m.get('type')}: yalnız BPE (Qwen) destekleniyor")
    kimlik = {i: t for t, i in m["vocab"].items()}
    ekli = {a["id"]: a for a in tj.get("added_tokens", [])}
    for i, a in ekli.items():
        kimlik[i] = a["content"]
    if max(kimlik) >= V:
        sys.exit(f"sözlükte {max(kimlik) + 1} token var, config vocab_size {V}")

    def ozel_gorunum(t: str) -> bool:
        return (t.startswith("<|") and t.endswith("|>")) or (t.startswith("<｜") and t.endswith("｜>"))

    toks, tip, say = [], [], {"normal": 0, "control": 0, "user_defined": 0, "pad": 0}
    for i in range(V):
        if i not in kimlik:
            toks.append(f"[PAD{i}]"); tip.append(gguf.TokenType.UNUSED); say["pad"] += 1
        elif i in ekli:
            toks.append(kimlik[i])
            if ekli[i].get("special") or ozel_gorunum(kimlik[i]):
                tip.append(gguf.TokenType.CONTROL); say["control"] += 1
            else:
                tip.append(gguf.TokenType.USER_DEFINED); say["user_defined"] += 1
        else:
            toks.append(kimlik[i]); tip.append(gguf.TokenType.NORMAL); say["normal"] += 1
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre(pre)
    w.add_token_list(toks)
    w.add_token_types(tip)
    sv = gguf.SpecialVocab(dizin, load_merges=True, n_vocab=V)
    if not sv.merges:
        sys.exit("merges okunamadı")
    sv.add_to_gguf(w)
    say["merges"] = len(sv.merges)
    say["ozel"] = {k: v for k, v in sv.special_token_ids.items()}
    return say


def yaz_qwen3moe(gguf, cikis: Path, hc: dict, oku: HFOkuyucu | None, *, sozluk: Path | None, nicem: GgmlNicem,
                 gomme_tip: str = "q4_k", cikis_tip: str = "q6_k", uzman_sec: dict | None = None,
                 ad: str = "Qwen3-30B-A3B REAP", bilgi: str = "", ilerleme: bool = True) -> dict:
    """oku None ise sentetik (gerçek boyut, rastgele Q3 kodları; yalnız hız/bellek).
    uzman_sec: {katman: [tutulan uzman kimlikleri]} (REAP puan dosyasından; budanmamış checkpoint'i doğrudan budar)."""
    import time
    c = qwen_hc_denetle(hc)
    L, D, Ek, hq, hkv, hd, ff, V = c["L"], c["D"], c["E"], c["hq"], c["hkv"], c["hd"], c["ff"], c["V"]
    E = len(uzman_sec[0]) if uzman_sec else Ek
    if uzman_sec:
        for i in range(L):
            u = uzman_sec[i]
            if len(u) != E or len(set(u)) != E or min(u) < 0 or max(u) >= Ek:
                sys.exit(f"katman {i}: geçersiz uzman listesi ({len(u)} uzman, checkpoint {Ek})")
    if E < c["k"]:
        sys.exit(f"{E} uzman < top-{c['k']}")
    for n_ in (D, hq * hd, ff):
        if n_ % QK:
            sys.exit(f"giriş boyutu {n_} 128'in katı değil (Q3_H128)")
    if D % 256 and any(t.endswith("_k") for t in (gomme_tip, cikis_tip)):
        sys.exit(f"k-nicem türleri satır boyunun 256'nın katı olmasını ister (D={D})")

    w = gguf.GGUFWriter(str(cikis), "qwen3moe", use_temp_file=True)
    w.add_name(ad)
    w.add_context_length(int(hc.get("max_position_embeddings", 40960)))
    w.add_embedding_length(D)
    w.add_block_count(L)
    w.add_feed_forward_length(int(hc.get("intermediate_size", ff * c["k"])))
    w.add_head_count(hq)
    w.add_head_count_kv(hkv)
    w.add_key_length(hd)
    w.add_value_length(hd)
    w.add_rope_freq_base(c["theta"])
    w.add_layer_norm_rms_eps(float(hc.get("rms_norm_eps", 1e-6)))
    w.add_expert_count(E)
    w.add_expert_used_count(int(c["k"]))
    w.add_expert_feed_forward_length(ff)
    w.add_file_type(160)                                  # LLAMA_FTYPE_MOSTLY_Q3_H128
    w.add_string("jifraf.quant.format", "W3A8_H: q3_h128 weights (RTN, group 128, Hadamard-128 folded into weights), "
                 f"q8_h128 activations; token_embd {gomme_tip}, output {cikis_tip}")
    if bilgi:
        w.add_string("jifraf.budama", bilgi)
    st = {"sozluk": None, "q3_tensor": 0, "q3_param": 0, "fp_param": 0, "gomme_tip": gomme_tip, "cikis_tip": cikis_tip,
          "uzman": E, "katman": L}
    if sozluk is not None:
        st["sozluk"] = sozluk_hf(gguf, w, sozluk, V)
    else:
        w.add_tokenizer_model("none")
        w.add_vocab_size(V)                               # sözlüksüz: n_vocab buradan okunur
    sayac: dict = {}
    rng = np.random.default_rng(0)
    T0 = time.time()

    def q3(W: torch.Tensor) -> np.ndarray:
        q, S, Z = rtn_q3(W)
        st["q3_tensor"] += 1; st["q3_param"] += W.numel()
        return q3_paketle(q.numpy(), S.reshape(W.shape[0], -1).numpy(), Z.reshape(W.shape[0], -1).numpy(), sayac)

    def q3_rastgele(o: int, n: int, E_: int | None = None) -> np.ndarray:
        G = n // QK
        sh = (o, G) if E_ is None else (E_, o, G)
        out = rng.integers(0, 256, size=sh + (52,), dtype=np.uint8)
        out[..., 0:2] = np.full(sh, 0.01, np.float16).view(np.uint8).reshape(sh + (2,))
        out[..., 2:4] = np.full(sh, 4, "<i2").view(np.uint8).reshape(sh + (2,))
        st["q3_tensor"] += 1; st["q3_param"] += (E_ or 1) * o * n
        return out.reshape(sh[:-1] + (G * 52,))

    def fp(ad_: str, a, tip="f32"):
        a = a.numpy() if isinstance(a, torch.Tensor) else a
        st["fp_param"] += a.size
        veri, tur = nicem(a.reshape(a.shape[0], -1) if a.ndim > 1 else a.reshape(1, -1), tip)
        if a.ndim == 1:
            veri = veri.reshape(-1)
        w.add_tensor(ad_, veri, raw_dtype=tur) if tur is not None else w.add_tensor(ad_, veri)

    def buyuk_fp(ad_: str, hf_ad: str, satir: int, tip: str):
        """Gömme/lm_head: parça parça nicemle (151936 x 2048 f32 = 1,2 GB tek seferde tutulmaz)."""
        if oku is not None:
            A = oku.al(hf_ad).numpy()
        else:
            A = None
        parca = []
        for s in range(0, satir, 16384):
            e = min(satir, s + 16384)
            a = A[s:e] if A is not None else rng.standard_normal((e - s, D), np.float32) * 0.02
            parca.append(nicem(a, tip)[0])
        veri = np.concatenate(parca)
        tur = nicem(np.zeros((1, D), np.float32), tip)[1]
        st["fp_param"] += satir * D
        w.add_tensor(ad_, veri, raw_dtype=tur) if tur is not None else w.add_tensor(ad_, veri)

    buyuk_fp("token_embd.weight", "model.embed_tokens.weight", V, gomme_tip)
    fp("output_norm.weight", oku.al("model.norm.weight") if oku else np.ones(D, np.float32))
    if not c["tie"]:
        buyuk_fp("output.weight", "lm_head.weight", V, cikis_tip)
    elif cikis_tip != gomme_tip:
        print(f"uyarı: bağlı gömme; lm_head token_embd'yi ({gomme_tip}) kullanır", file=sys.stderr)
    for i in range(L):
        ti = time.time()
        p = f"model.layers.{i}."
        g = (lambda n_: oku.al(p + n_)) if oku else None
        fp(f"blk.{i}.attn_norm.weight", g("input_layernorm.weight") if g else np.ones(D, np.float32))
        fp(f"blk.{i}.ffn_norm.weight", g("post_attention_layernorm.weight") if g else np.ones(D, np.float32))
        fp(f"blk.{i}.attn_q_norm.weight", g("self_attn.q_norm.weight") if g else np.ones(hd, np.float32))
        fp(f"blk.{i}.attn_k_norm.weight", g("self_attn.k_norm.weight") if g else np.ones(hd, np.float32))
        for src, dst, (o, n_) in (("q_proj", "attn_q", (hq * hd, D)), ("k_proj", "attn_k", (hkv * hd, D)),
                                  ("v_proj", "attn_v", (hkv * hd, D)), ("o_proj", "attn_output", (D, hq * hd))):
            if g:
                Wt = g(f"self_attn.{src}.weight")
                assert tuple(Wt.shape) == (o, n_), (src, tuple(Wt.shape))
                veri = q3(Wt)
            else:
                veri = q3_rastgele(o, n_)
            w.add_tensor(f"blk.{i}.{dst}.weight", veri, raw_dtype=gguf.GGMLQuantizationType.Q3_H128)
        sec = uzman_sec[i] if uzman_sec else list(range(Ek))
        if g:
            R = g("mlp.gate.weight")
            assert tuple(R.shape) == (Ek, D), tuple(R.shape)
            fp(f"blk.{i}.ffn_gate_inp.weight", R[sec].contiguous())
        else:
            fp(f"blk.{i}.ffn_gate_inp.weight", rng.standard_normal((E, D), np.float32) * 0.02)
        birlesik = oku is not None and oku.var(p + "mlp.experts.gate_up_proj")
        for k_, dst, (o, n_) in (("gate", "ffn_gate_exps", (ff, D)), ("up", "ffn_up_exps", (ff, D)),
                                 ("down", "ffn_down_exps", (D, ff))):
            if not g:
                veri = q3_rastgele(o, n_, E)
            else:
                parca = []
                if birlesik:                                   # transformers v5: gate_up_proj (E, 2ff, D), down_proj (E, D, ff)
                    B_ = g("mlp.experts.gate_up_proj" if k_ != "down" else "mlp.experts.down_proj")[sec]
                    if k_ == "gate":
                        B_ = B_[:, :ff]
                    elif k_ == "up":
                        B_ = B_[:, ff:]
                    mats = [B_[j] for j in range(E)]
                else:
                    mats = (g(f"mlp.experts.{e}.{k_}_proj.weight") for e in sec)
                for Wt in mats:
                    assert tuple(Wt.shape) == (o, n_), (k_, tuple(Wt.shape))
                    parca.append(q3(Wt))
                veri = np.stack(parca)
            w.add_tensor(f"blk.{i}.{dst}.weight", veri, raw_dtype=gguf.GGMLQuantizationType.Q3_H128)
        if ilerleme:
            print(f"[jif2gguf] katman {i + 1}/{L} ({time.time() - ti:.1f} sn, toplam {(time.time() - T0) / 60:.1f} dk)",
                  file=sys.stderr, flush=True)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    st.update(sayac)
    st["bayt"] = cikis.stat().st_size
    st["q3_bpw"] = round(52 * 8 / 128, 3)
    st["nicemleyici"] = getattr(nicem, "lib_yol", "gguf-py numpy")
    st["sure_dk"] = round((time.time() - T0) / 60, 2)
    return st


def reap_secimi(yol: Path, K: int, L: int) -> dict:
    """reap_qwen3.py'nin reap_puanlari.json'u -> {katman: tutulan uzmanlar (K)}."""
    p = json.loads(Path(yol).read_text())
    out = {}
    for i in range(L):
        t = p.get(str(i), {}).get("tutulan", {}).get(str(K))
        if t is None:
            sys.exit(f"{yol}: katman {i} için K={K} tutulan listesi yok (reap_qwen3.py --uzman ile K'yi verin)")
        out[i] = sorted(int(x) for x in t)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--llama-cpp", help="yamalı llama.cpp dizini (gguf-py buradan yüklenir)")
    p.add_argument("--ckpt", type=Path, help="{'cfg', 'sd', 'logit_bias'} torch dosyası (JIFRAF)")
    p.add_argument("--hf", type=Path, help="Qwen3-MoE HF dizini (config.json, *.safetensors, tokenizer.json) -> qwen3moe")
    p.add_argument("--hf-depo", help="qwen3moe: HF depo adı; parçalar gerektikçe --hf dizinine indirilir")
    p.add_argument("--sil-parca", action="store_true", help="qwen3moe --hf-depo: işi biten safetensors parçasını sil")
    p.add_argument("--sentetik", choices=sorted(SENTETIK) + ["qwen3moe48"])
    p.add_argument("--cikis", type=Path, required=True)
    p.add_argument("--rtn", action="store_true", help="JIFRAF: tam duyarlıklı ağırlıkları burada RTN W3A8_H ile nicemle")
    p.add_argument("--fp-tip", default="f32", choices=("f32", "f16"), help="JIFRAF: gömme/lm_head/router türü")
    p.add_argument("--gating", default="sigmoid", choices=("sigmoid", "softmax"))
    p.add_argument("--spm", help="SentencePiece .model (64k JIFRAF sözlüğü); verilmezse sözlüksüz (token kimlikleri)")
    p.add_argument("--reap", type=Path, help="qwen3moe: reap_puanlari.json; budanmamış checkpoint'i --uzman K'ye budar")
    p.add_argument("--uzman", type=int, default=48, help="qwen3moe: --reap ile tutulacak uzman sayısı (katman başına)")
    p.add_argument("--gomme-tip", default="q4_k", choices=QWEN_TIPLER, help="qwen3moe: token_embd türü")
    p.add_argument("--cikis-tip", default="q6_k", choices=QWEN_TIPLER, help="qwen3moe: output (lm_head) türü")
    p.add_argument("--ggml-lib", help="libggml-base yolu (verilmezse --llama-cpp/build altında aranır)")
    p.add_argument("--sozluksuz", action="store_true", help="qwen3moe: tokenizer.json'u yazma")
    p.add_argument("--ad", default=None)
    a = p.parse_args()
    gguf = gguf_yukle(a.llama_cpp)
    if a.hf or a.sentetik == "qwen3moe48":
        nicem = GgmlNicem(gguf, a.llama_cpp, a.ggml_lib)
        if a.hf:
            oku = HFOkuyucu(a.hf, depo=a.hf_depo, sil=a.sil_parca)
            hc = json.loads((a.hf / "config.json").read_text())
            Ek = hc.get("num_experts") or hc.get("num_local_experts")
            sec, bilgi = None, f"{Ek} uzman (checkpoint'teki gibi)"
            if a.reap:
                sec = reap_secimi(a.reap, a.uzman, hc["num_hidden_layers"])
                bilgi = f"REAP: katman başına {a.uzman}/{Ek} uzman ({a.reap.name})"
            oku.gereken(qwen_okunacak(hc, oku, sec))
            sozluk = None if a.sozluksuz or not (a.hf / "tokenizer.json").exists() else a.hf
            if sozluk is None and not a.sozluksuz:
                print("uyarı: tokenizer.json yok, sözlüksüz yazılıyor", file=sys.stderr)
        else:
            hc, oku, sec, sozluk = QWEN3_30B_A3B, None, None, None
            sec = {i: list(range(a.uzman)) for i in range(hc["num_hidden_layers"])}
            bilgi = f"sentetik: Qwen3-30B-A3B boyutları, katman başına {a.uzman}/128 uzman, rastgele kodlar"
        st = yaz_qwen3moe(gguf, a.cikis, hc, oku, sozluk=sozluk, nicem=nicem, gomme_tip=a.gomme_tip,
                          cikis_tip=a.cikis_tip, uzman_sec=sec, ad=a.ad or "Qwen3-30B-A3B REAP", bilgi=bilgi)
        if oku is not None:
            oku.kapat()
        st["budama"] = bilgi
        print(json.dumps(st, indent=1, ensure_ascii=False))
        return
    if a.sentetik:
        cfg = SENTETIK[a.sentetik]
        sd = sentetik_sd(cfg)
        lb = None
    else:
        ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        cfg, sd, lb = ck["cfg"], ck["sd"], ck.get("logit_bias")
    st = yaz(gguf, a.cikis, cfg, sd, lb, a.rtn, a.fp_tip, a.gating, a.spm, a.ad or "JIFRAF")
    print(json.dumps(st, indent=1))


if __name__ == "__main__":
    main()
