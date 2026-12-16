"""Sohbet tokenlarını tok_64k'ye ve modele ekler (yoksa).

Girdi: --tok tok_64k.model, --hf HF klasörü (mt2jif.py --hf çıktısı: config.json, model.safetensors, logit_bias.npy).
Çıktı: --out klasörü: aynı HF biçimi (vocab genişlemiş), tok_sohbet.model (sözlüğün sonuna USER_DEFINED parçalar),
       ozel_tokenlar.json {"ozel": {token: id}, "sep", "vocab", "vocab_eski", "maske", "eklenen"}.

Token zaten tok_64k'de varsa (ör. JIFRAF tokenizer.py düzenindeki <|user|> gibi) kimliği aynen kullanılır, satır eklenmez.
Eklenen satırların başlangıcı:
  gömme  : tanım sözcüğünün (ör. <|user|> -> "Kullanıcı:") SP parçalarının gömme ortalaması; <|end|> -> ayraç (sep) gömmesi
  çıkış  : aynı parçaların lm_head ortalaması; <|end|> -> sep satırı (belge sonu ile aynı yerden başlar)
  bias   : parçaların logit bias ortalaması; <|end|> -> sep bias'ı; yedek tokenlar -> en küçük bias - 5 (üretilmesin)
Sözlük --hizala katına (varsayılan 128) yedek tokenlarla tamamlanır (TPU'da gömme boyutu düzgün bölünsün).
Kullanım: python sozluk_genislet.py --tok tok_64k.model --hf HF_DIR --out HF_SOHBET [--hizala 128]"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sablon import SOHBET_TOKENLARI  # noqa: E402

TANIM = {"<|system|>": "Sistem:", "<|user|>": "Kullanıcı:", "<|assistant|>": "Asistan:", "<|end|>": None,
         "<|tool_call|>": "Araç çağrısı: {", "<|/tool_call|>": "}", "<|tool_result|>": "Araç sonucu:",
         "<|/tool_result|>": "Sonuç bitti.", "<|think|>": "Düşünce:", "<|/think|>": "Düşünce bitti."}


def sp_genislet(tok: Path, out_model: Path, hizala: int):
    import sentencepiece as spm
    from sentencepiece import sentencepiece_model_pb2 as pb
    sp = spm.SentencePieceProcessor(model_file=str(tok))
    m = pb.ModelProto()
    m.ParseFromString(tok.read_bytes())
    V0 = len(m.pieces)
    assert V0 == sp.get_piece_size()
    var = {p.piece: i for i, p in enumerate(m.pieces)}
    ozel, eklenen = {}, []
    for t in SOHBET_TOKENLARI:
        if t in var:
            ozel[t] = var[t]
        else:
            yeni = m.pieces.add()
            yeni.piece, yeni.score, yeni.type = t, 0.0, pb.ModelProto.SentencePiece.USER_DEFINED
            ozel[t] = len(m.pieces) - 1
            eklenen.append(t)
    if eklenen and hizala > 1:
        i = 0
        while len(m.pieces) % hizala:
            ad = f"<|reserved_sohbet_{i}|>"
            i += 1
            if ad in var:
                continue
            yeni = m.pieces.add()
            yeni.piece, yeni.score, yeni.type = ad, 0.0, pb.ModelProto.SentencePiece.USER_DEFINED
            eklenen.append(ad)
    out_model.write_bytes(m.SerializeToString())
    sp2 = spm.SentencePieceProcessor(model_file=str(out_model))
    assert sp2.get_piece_size() == len(m.pieces)
    for t, i in ozel.items():  # genişlemiş modelde özel dizge tek token olarak kodlanmalı
        assert sp2.piece_to_id(t) == i, (t, i, sp2.piece_to_id(t))
    sep = sp.bos_id() if sp.bos_id() >= 0 else sp.eos_id()
    assert sep >= 0, "tok_64k'de bos/eos yok: ayraç belirlenemedi"
    maske = sp.pad_id() if sp.pad_id() >= 0 else sp.unk_id()
    assert maske >= 0 and maske not in ozel.values() and maske != sep, maske
    return sp, ozel, eklenen, V0, len(m.pieces), sep, maske


def satir_baslat(sp, W_emb, W_out, bias, ozel, eklenen, V0, sep):
    V1 = V0 + len(eklenen)
    D = W_emb.shape[1]
    E = np.zeros((V1, D), np.float32); E[:V0] = W_emb[:V0]
    O = np.zeros((V1, W_out.shape[1]), np.float32); O[:V0] = W_out[:V0]
    B = np.zeros(V1, np.float32); B[:V0] = bias[:V0]
    ort_e = W_emb[:V0].mean(0)
    for t in eklenen:
        i = V0 + eklenen.index(t)
        if t in TANIM:
            if TANIM[t] is None:  # <|end|>
                E[i], O[i], B[i] = W_emb[sep], W_out[sep], bias[sep]
            else:
                p = [x for x in sp.encode(TANIM[t]) if x < V0]
                E[i], O[i], B[i] = W_emb[p].mean(0), W_out[p].mean(0), bias[p].mean()
        else:  # yedek
            E[i], O[i], B[i] = ort_e, 0.0, bias[:V0].min() - 5.0
    return E, O, B


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", type=Path, required=True)
    ap.add_argument("--hf", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hizala", type=int, default=128)
    a = ap.parse_args()
    from safetensors.numpy import load_file, save_file
    a.out.mkdir(parents=True, exist_ok=True)
    sp, ozel, eklenen, V0, V1, sep, maske = sp_genislet(a.tok, a.out / "tok_sohbet.model", a.hizala)
    shutil.copy(a.tok, a.out / "tok_64k.model")  # içerik kodlaması özgün modelle yapılır
    W = load_file(str(a.hf / "model.safetensors"))
    W = {k: np.asarray(v, dtype=np.float32) for k, v in W.items()}
    bias_yol = a.hf / "logit_bias.npy"
    bias = np.load(bias_yol).astype(np.float32).reshape(-1) if bias_yol.exists() else np.zeros(V0, np.float32)
    emb = W["model.embed_tokens.weight"]
    out = W.get("lm_head.weight", emb)
    assert emb.shape[0] == V0, f"model sözlüğü {emb.shape[0]} != tok_64k {V0}"
    if eklenen:
        E, O, B = satir_baslat(sp, emb, out, bias, ozel, eklenen, V0, sep)
        W["model.embed_tokens.weight"], W["lm_head.weight"], bias = E, O, B
    for f in os.listdir(a.hf):
        if f not in ("model.safetensors", "logit_bias.npy", "tokenizer.json", "tokenizer_config.json",
                     "special_tokens_map.json", "special_tokens.json") and os.path.isfile(a.hf / f):  # eski HF tokenizer'ı sohbet tokenlarını bilmez
            shutil.copy(a.hf / f, a.out / f)
    hc = json.loads((a.hf / "config.json").read_text())
    hc.update({"vocab_size": V1, "tie_word_embeddings": False, "bos_token_id": sep, "eos_token_id": ozel["<|end|>"],
               "pad_token_id": maske})
    (a.out / "config.json").write_text(json.dumps(hc, indent=1))
    save_file(W, str(a.out / "model.safetensors"))
    np.save(a.out / "logit_bias.npy", bias.astype(np.float32))
    oz = {"ozel": ozel, "sep": sep, "vocab": V1, "vocab_eski": V0, "maske": maske, "eklenen": eklenen,
          "end": ozel["<|end|>"]}
    (a.out / "ozel_tokenlar.json").write_text(json.dumps(oz, indent=1, ensure_ascii=False))
    (a.out / "generation_config.json").write_text(json.dumps(
        {"bos_token_id": sep, "eos_token_id": ozel["<|end|>"], "pad_token_id": maske}, indent=1))
    print(f"[sozluk] {V0} -> {V1} (eklenen {len(eklenen)}: {[t for t in eklenen if 'reserved' not in t]}), sep {sep}, "
          f"maske {maske}, <|end|> {ozel['<|end|>']}", flush=True)


if __name__ == "__main__":
    main()
