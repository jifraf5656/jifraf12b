"""Onarım eğitimi verisi: Türkçe ağırlıklı karışım -> Qwen tokenizer -> MaxText mmap_npy (Megatron .bin/.idx, int32).

Kaynaklar (HF akışı, varsayılan): epfml/FineWeb2-HQ tur_Latn (TR) ve HuggingFaceFW/fineweb-edu sample-10BT (EN).
Her belge ids + [<|endoftext|>] olarak yazılır (MaxText: mmap_eod_id=<|endoftext|> id'si; reset_attention_mask=false).
Ölçüm setiyle 8 kelimelik ortak dizi paylaşan belgeler atılır (reap_qwen3.py ile aynı sızıntı ölçütü).
Qwen sözlüğü 65535'ten büyük olduğu için tokenlar int32 (Megatron dtype kodu 4).

  python veri_onarim.py --tok Qwen/Qwen3-30B-A3B-Base --eval tr_alt14.jsonl --out /tmp/veri --mtok 60 --tr 0.8
  python veri_onarim.py ... --yerel-tr tr.jsonl --yerel-en en.jsonl          # HF yerine yerel jsonl (test)
  python veri_onarim.py ... --mtok 1100 --isci 32 --ek-yasak tum_sorular.jsonl   # uzun eğitim: paralel, sinav_tr sızıntısı da
Çıktı: OUT/{tr,en}_train.{bin,idx}, OUT/{tr,en}_val.{bin,idx}, OUT/veri_ozet.json
"""
from __future__ import annotations

import argparse
import hashlib
import multiprocessing as mp
import json
import os
import re
import struct
import time
from pathlib import Path

import numpy as np

MAGIC = b"MMIDIDX\x00\x00"
_WORD = re.compile(r"\w+", re.UNICODE)


def tr_lower(s: str) -> str:
    return s.replace("I", "ı").replace("İ", "i").lower()


def ngram_kumesi(text: str, n: int = 8) -> set[bytes]:
    ws = _WORD.findall(tr_lower(text))
    return {hashlib.blake2b(" ".join(ws[i:i + n]).encode(), digest_size=8).digest() for i in range(len(ws) - n + 1)}


class MegatronYazici:
    """int32 Megatron indexed dataset yazıcısı (MaxText mmap / mmap_npy okur)."""

    def __init__(self, prefix: Path):
        self.prefix = Path(prefix)
        self.f = open(str(prefix) + ".bin", "wb")
        self.boy: list[int] = []
        self.tok = 0

    def ekle(self, ids) -> None:
        a = np.asarray(ids, dtype=np.int32)
        self.f.write(a.tobytes())
        self.boy.append(len(a))
        self.tok += len(a)

    def kapat(self) -> None:
        self.f.close()
        n = len(self.boy)
        boy = np.asarray(self.boy, dtype=np.int32)
        ptr = np.zeros(n, dtype=np.int64)
        if n:
            ptr[1:] = np.cumsum(boy[:-1].astype(np.int64)) * 4
        with open(str(self.prefix) + ".idx", "wb") as f:
            f.write(MAGIC)
            f.write(struct.pack("<Q", 1))
            f.write(struct.pack("<B", 4))          # int32
            f.write(struct.pack("<Q", n))
            f.write(struct.pack("<Q", n + 1))
            f.write(boy.tobytes())
            f.write(ptr.tobytes())
            f.write(np.arange(n + 1, dtype=np.int64).tobytes())


def oku(prefix) -> list[np.ndarray]:
    with open(str(prefix) + ".idx", "rb") as f:
        assert f.read(9) == MAGIC
        f.read(8)
        assert struct.unpack("<B", f.read(1))[0] == 4
        n = struct.unpack("<Q", f.read(8))[0]
        f.read(8)
        boy = np.frombuffer(f.read(4 * n), dtype=np.int32)
        ptr = np.frombuffer(f.read(8 * n), dtype=np.int64)
    b = np.memmap(str(prefix) + ".bin", dtype=np.int32, mode="r")
    return [np.asarray(b[p // 4: p // 4 + l]) for p, l in zip(ptr, boy)]


def akis(ad: str, a):
    yerel = a.yerel_tr if ad == "tr" else a.yerel_en
    if yerel:
        with open(yerel, encoding="utf-8") as f:
            for l in f:
                if l.strip():
                    yield json.loads(l)["text"]
        return
    from datasets import load_dataset
    depo, conf = (a.tr_hf, a.tr_conf) if ad == "tr" else (a.en_hf, a.en_conf)
    ds = load_dataset(depo, conf, split="train", streaming=True).shuffle(seed=a.tohum, buffer_size=10_000)
    for r in ds:
        yield r.get("text") or ""


# İşçi süreçleri fork ile bu küresel değerleri devralır (yasak kümesi bir kez kurulur, kopyalanmaz).
_IS: dict = {}


def _isci_kur(tok_ad: str) -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if "tok" not in _IS:
        from transformers import AutoTokenizer
        _IS["tok"] = AutoTokenizer.from_pretrained(tok_ad)


def _parti_isle(metinler: list[str]):
    """Süzgeç + tokenlama: (ids listeleri, sayaçlar). Sıra korunur."""
    st = {"girdi": len(metinler), "kisa": 0, "sizinti": 0, "gecti": 0, "bayt": 0}
    gec = []
    for t in metinler:
        if len(t) < _IS["min_karakter"]:
            st["kisa"] += 1
        elif _IS["yasak"] and ngram_kumesi(t) & _IS["yasak"]:
            st["sizinti"] += 1
        else:
            st["gecti"] += 1
            st["bayt"] += len(t.encode("utf-8"))
            gec.append(t)
    ids = _IS["tok"](gec, add_special_tokens=False)["input_ids"] if gec else []
    m = _IS["belge_max_tok"]
    return [np.asarray(x[:m] + [_IS["eod"]], dtype=np.int32) for x in ids], st


def _partiler(it, n: int):
    p: list[str] = []
    for t in it:
        p.append(t)
        if len(p) >= n:
            yield p
            p = []
    if p:
        yield p


def kaynak_yaz(ad: str, hedef_tok: int, tok, eod: int, yasak: set, a) -> dict:
    out = Path(a.out)
    yaz, val = MegatronYazici(out / f"{ad}_train"), MegatronYazici(out / f"{ad}_val")
    st = {"girdi": 0, "kisa": 0, "sizinti": 0, "gecti": 0, "bayt": 0}
    t0 = son = time.time()
    _IS.update(yasak=yasak, eod=eod, min_karakter=a.min_karakter, belge_max_tok=a.belge_max_tok, tok=tok)
    havuz = None
    if a.isci > 1:
        havuz = mp.get_context("fork").Pool(a.isci, initializer=_isci_kur, initargs=(a.tok,))
        sonuclar = havuz.imap(_parti_isle, _partiler(akis(ad, a), 256), chunksize=1)
    else:
        sonuclar = map(_parti_isle, _partiler(akis(ad, a), 256))
    try:
        for idler, s in sonuclar:
            for k, v in s.items():
                st[k] += v
            for ids in idler:
                (val if len(val.boy) < a.val_belge else yaz).ekle(ids)
            if time.time() - son > 60:
                son = time.time()
                print(f"[veri {ad}] {yaz.tok / 1e6:.1f}/{hedef_tok / 1e6:.0f}M tok "
                      f"({yaz.tok / max(1, son - t0) / 1e3:.0f}K tok/s) {st}", flush=True)
            if yaz.tok >= hedef_tok:
                break
    finally:
        if havuz is not None:
            havuz.terminate()
    yaz.kapat(); val.kapat()
    r = {"kaynak": ad, "tok": yaz.tok, "belge": len(yaz.boy), "val_tok": val.tok, "val_belge": len(val.boy),
         "bayt_per_tok": round(st["bayt"] / max(1, yaz.tok + val.tok), 3), "sure_dk": round((time.time() - t0) / 60, 1), **st}
    print(f"[veri {ad}] bitti {r}", flush=True)
    return r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", required=True)
    ap.add_argument("--eval", required=True, help="sızıntı denetimi için ölçüm jsonl'ı")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mtok", type=float, default=60, help="toplam eğitim tokenı (milyon)")
    ap.add_argument("--tr", type=float, default=0.8, help="TR payı (gerisi EN)")
    ap.add_argument("--tr-hf", default="epfml/FineWeb2-HQ")
    ap.add_argument("--tr-conf", default="tur_Latn")
    ap.add_argument("--en-hf", default="HuggingFaceFW/fineweb-edu")
    ap.add_argument("--en-conf", default="sample-10BT")
    ap.add_argument("--yerel-tr", default=None)
    ap.add_argument("--yerel-en", default=None)
    ap.add_argument("--min-karakter", type=int, default=200)
    ap.add_argument("--belge-max-tok", type=int, default=16384)
    ap.add_argument("--val-belge", type=int, default=64)
    ap.add_argument("--tohum", type=int, default=1234)
    ap.add_argument("--isci", type=int, default=1, help="süzgeç + tokenlama süreç sayısı")
    ap.add_argument("--ek-yasak", action="append", default=[],
                    help="sızıntı denetimine eklenecek soru jsonl'ı (sinav_tr: pasaj, soru, seçenekler ayrı ayrı)")
    a = ap.parse_args(argv)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")   # fork'tan önce Rust iş parçacığı açılmasın
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tok)
    eod = tok.convert_tokens_to_ids("<|endoftext|>")
    yasak: set = set()
    with open(a.eval, encoding="utf-8") as f:
        for l in f:
            if l.strip():
                yasak |= ngram_kumesi(json.loads(l)["text"])
    ek_n = len(yasak)
    for yol in a.ek_yasak:
        with open(yol, encoding="utf-8") as f:
            for l in f:
                if l.strip():
                    r = json.loads(l)
                    for alan in [r.get("pasaj"), r.get("soru"), *(r.get("secenekler") or {}).values(), r.get("text")]:
                        if alan:
                            yasak |= ngram_kumesi(str(alan))
    print(f"[veri] yasak 8-gram: ölçüm seti {ek_n}, ek ile toplam {len(yasak)}", flush=True)
    toplam = a.mtok * 1e6
    sonuc = {"eod": eod, "tr_payi": a.tr, "yasak_8gram": len(yasak), "ek_yasak": [Path(y).name for y in a.ek_yasak],
             "kaynaklar": {}}
    for ad, pay in (("tr", a.tr), ("en", 1 - a.tr)):
        if pay > 0:
            sonuc["kaynaklar"][ad] = kaynak_yaz(ad, int(toplam * pay), tok, eod, yasak, a)
    Path(a.out, "veri_ozet.json").write_text(json.dumps(sonuc, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
