"""CPU uçtan uca deneme için yerine geçen girdiler (gerçek veri/kayıt bu ortamdan indirilemediğinde).

Üretir (--out altına):
  veri/sohbet_tr.jsonl     : --duet klasöründeki messages biçimli dosyalardan + ifade_a/referans çiftlerinden sohbetler
                             (bir kısmı iki turlu birleştirilir; sistem mesajı yarısında atılır). Gerçek dosyayla aynı şema.
  veri/ajan_json_tr.jsonl  : 4 araç şemasıyla (OpenAI biçimi) üretilmiş tek turlu araç çağrısı örnekleri, aynı şema.
  tok/tok_64k.model        : küçük SentencePiece unigram (varsayılan 3000; pad kapalı, bos=1 -> gerçek tok_64k'deki
                             belirsizliği, pad_id=-1 durumunu sınar).
  tohum_hf/                : küçük rastgele Qwen3 (HF biçimi, bağsız lm_head) + logit_bias.npy + tohum_hf_ozet.json.
Kullanım: python yerine_gecen.py --duet /mnt/project-files/jifraf-duet --out /tmp/sft_deneme [--vocab 3000]"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ARACLAR = [
    {"type": "function", "function": {"name": "hava_durumu", "description": "Bir şehrin hava durumunu getirir.",
     "parameters": {"type": "object", "properties": {"sehir": {"type": "string"}, "gun": {"type": "string", "enum": ["bugün", "yarın"]}},
                    "required": ["sehir"]}}},
    {"type": "function", "function": {"name": "doviz_kuru", "description": "İki para birimi arasındaki kuru verir.",
     "parameters": {"type": "object", "properties": {"kaynak": {"type": "string"}, "hedef": {"type": "string"}, "miktar": {"type": "number"}},
                    "required": ["kaynak", "hedef"]}}},
    {"type": "function", "function": {"name": "takvim_ekle", "description": "Takvime etkinlik ekler.",
     "parameters": {"type": "object", "properties": {"baslik": {"type": "string"}, "tarih": {"type": "string"}, "saat": {"type": "string"}},
                    "required": ["baslik", "tarih"]}}},
    {"type": "function", "function": {"name": "hesapla", "description": "Bir aritmetik ifadeyi hesaplar.",
     "parameters": {"type": "object", "properties": {"ifade": {"type": "string"}}, "required": ["ifade"]}}},
]
SEHIR = ["Ankara", "İzmir", "Trabzon", "Erzurum", "Antalya", "Kayseri", "Edirne", "Van", "Bursa", "Mardin"]
PARA = [("dolar", "USD"), ("avro", "EUR"), ("sterlin", "GBP"), ("yen", "JPY")]
ETKINLIK = ["diş randevusu", "proje toplantısı", "annemin doğum günü", "kod incelemesi", "spor salonu"]
GUN = ["12 Ocak", "3 Şubat", "20 Mart", "7 Nisan", "15 Mayıs"]


def arac_ornekleri(n, rnd):
    out = []
    for i in range(n):
        tur = i % 4
        if tur == 0:
            s, g = rnd.choice(SEHIR), rnd.choice(["bugün", "yarın"])
            u, c = f"{s} için {g} hava nasıl olacak?", {"name": "hava_durumu", "arguments": {"sehir": s, "gun": g}}
        elif tur == 1:
            (ad, kod), m = rnd.choice(PARA), rnd.choice([1, 50, 100, 250])
            u, c = f"{m} {ad} kaç Türk lirası eder?", {"name": "doviz_kuru", "arguments": {"kaynak": kod, "hedef": "TRY", "miktar": m}}
        elif tur == 2:
            e, gn, sa = rnd.choice(ETKINLIK), rnd.choice(GUN), rnd.choice(["09:30", "14:00", "18:15"])
            u, c = f"{gn} saat {sa} için takvime {e} ekler misin?", {"name": "takvim_ekle", "arguments": {"baslik": e, "tarih": gn, "saat": sa}}
        else:
            a_, b_ = rnd.randint(10, 999), rnd.randint(2, 99)
            u, c = f"{a_} çarpı {b_} kaç eder, hesaplar mısın?", {"name": "hesapla", "arguments": {"ifade": f"{a_}*{b_}"}}
        tools = rnd.sample(ARACLAR, k=rnd.randint(1, 4))
        if all(t["function"]["name"] != c["name"] for t in tools):
            tools.append(next(t for t in ARACLAR if t["function"]["name"] == c["name"]))
        out.append({"id": f"arac-{i}", "kaynak": "yerine_arac", "lisans": "deneme", "uretim": "betik", "dogrulandi": True,
                    "tools": tools, "messages": [{"role": "user", "content": u},
                                                 {"role": "assistant", "content": "", "tool_calls": [
                                                     {"type": "function", "function": c}]}],
                    "hedef_json": json.dumps({"tool_calls": [c]}, ensure_ascii=False)})
    return out


def sohbet_ornekleri(duet: Path, rnd):
    sohbet = []
    for f in sorted(duet.glob("*.jsonl")):
        for i, l in enumerate(f.open(encoding="utf-8")):
            if not l.strip():
                continue
            r = json.loads(l)
            if "messages" in r:
                m = [x for x in r["messages"] if x.get("content")]
            elif r.get("ifade_a") and r.get("referans"):
                m = [{"role": "user", "content": r["ifade_a"]}, {"role": "assistant", "content": r["referans"]}]
            else:
                continue
            if m and m[0]["role"] == "system" and rnd.random() < 0.5:
                m = m[1:]
            sohbet.append({"id": f"{f.stem}-{i}", "kaynak": f"yerine_{f.stem}", "lisans": "deneme", "messages": m})
    rnd.shuffle(sohbet)
    # bir kısmını iki turlu yap (çok turlu maske ve kesme yolu sınansın)
    cift = []
    for k in range(0, len(sohbet) // 4 * 2, 2):
        a_, b_ = sohbet[k], sohbet[k + 1]
        mb = [x for x in b_["messages"] if x["role"] != "system"]
        cift.append({"id": a_["id"] + "+" + b_["id"], "kaynak": "yerine_cok_turlu", "lisans": "deneme",
                     "messages": a_["messages"] + mb})
    return sohbet + cift


def tokenizer(metinler, out: Path, vocab: int):
    import sentencepiece as spm
    out.parent.mkdir(parents=True, exist_ok=True)
    gecici = out.parent / "egitim.txt"
    gecici.write_text("\n".join(metinler), encoding="utf-8")
    spm.SentencePieceTrainer.train(input=str(gecici), model_prefix=str(out.with_suffix("")), model_type="unigram",
                                   vocab_size=vocab, character_coverage=0.9999, byte_fallback=True, split_digits=True,
                                   normalization_rule_name="identity", remove_extra_whitespaces=False,
                                   hard_vocab_limit=False, minloglevel=2)
    gecici.unlink()


def kucuk_hf(out: Path, V: int, sep: int, tohum=0):
    import numpy as np
    import torch
    from safetensors.torch import save_file
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(tohum)
    c = Qwen3Config(vocab_size=V, hidden_size=64, intermediate_size=192, num_hidden_layers=2, num_attention_heads=4,
                    num_key_value_heads=2, head_dim=16, max_position_embeddings=4096, rope_theta=1000000.0,
                    rms_norm_eps=1e-6, tie_word_embeddings=False, bos_token_id=sep, eos_token_id=sep, torch_dtype="float32")
    m = Qwen3ForCausalLM(c)
    out.mkdir(parents=True, exist_ok=True)
    c.save_pretrained(out)
    save_file({k: v.contiguous() for k, v in m.state_dict().items()}, str(out / "model.safetensors"))
    np.save(out / "logit_bias.npy", (np.random.default_rng(tohum).standard_normal(V) * 0.1).astype(np.float32))
    (out / "tohum_hf_ozet.json").write_text(json.dumps({"vocab": V, "sep": sep, "not": "CPU denemesi için rastgele küçük model"}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duet", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--vocab", type=int, default=3000)
    ap.add_argument("--arac", type=int, default=240)
    a = ap.parse_args()
    rnd = random.Random(20261216)
    (a.out / "veri").mkdir(parents=True, exist_ok=True)
    sohbet = sohbet_ornekleri(a.duet, rnd)
    ajan = arac_ornekleri(a.arac, rnd)
    for ad, rr in (("sohbet_tr", sohbet), ("ajan_json_tr", ajan)):
        with open(a.out / "veri" / f"{ad}.jsonl", "w", encoding="utf-8") as f:
            for r in rr:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    metinler = [m["content"] for r in sohbet for m in r["messages"]] + [r["messages"][0]["content"] for r in ajan]
    metinler += [json.dumps(t, ensure_ascii=False) for t in ARACLAR] + [r["hedef_json"] for r in ajan]
    tok = a.out / "tok" / "tok_64k.model"
    tokenizer(metinler, tok, a.vocab)
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=str(tok))
    kucuk_hf(a.out / "tohum_hf", sp.get_piece_size(), sp.bos_id())
    import shutil
    shutil.copy(tok, a.out / "tohum_hf" / "tok_64k.model")
    print(f"[yerine_gecen] sohbet {len(sohbet)}, ajan {len(ajan)}, vocab {sp.get_piece_size()} "
          f"(pad {sp.pad_id()}, unk {sp.unk_id()}, bos {sp.bos_id()}, eos {sp.eos_id()})", flush=True)


if __name__ == "__main__":
    main()
