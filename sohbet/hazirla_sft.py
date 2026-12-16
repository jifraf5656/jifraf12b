"""SFT verisini sohbet şablonuyla belirteçler, kayıp maskesini kurar, parquet'e yazar.

Girdi (derle_sft_tr.py çıktısı, Kaggle'da newaff/jifraf2b-sft-tr-veri):
  sohbet_tr.jsonl   {"id", "kaynak", "messages": [{"role": "user"|"assistant", "content"}]}
  ajan_json_tr.jsonl {"id", "kaynak", "tools": [...], "messages": [user, assistant(tool_calls)], "hedef_json"}
  --ek: aynı "messages" biçiminde başka dosyalar (ör. jifraf-duet/kol_c_egitim.jsonl), isteğe bağlı.
Çıktı (--out):
  train/part-0000k.parquet, val/part-00000.parquet: sütunlar inputs, targets (list<int32>), id, kaynak.
    targets = inputs, kayba girmeyen konumlarda maske kimliği. MaxText ShiftData hedefi bir sola kaydırır ve maske
    kimliğine eşit hedefleri kayıptan çıkarır; PyTorch tarafında etiket = (targets != maske ? inputs : -100).
  meta.json: sayımlar, atılanlar (gerekçesiyle), token istatistikleri, adım hesabı için paketlenmiş dizi tahmini.
  ornekler.txt: kaynak başına birkaç örnek; kayba giren kısım [[...]] içinde.
Sızıntı: --sinav verilirse her örnek sinav_tr ile yeniden 8-gram denetiminden geçer (derle_sft_tr.py zaten yapıyor;
  bu ikinci kontrol, veri sonradan değişirse diye).
Kullanım: python hazirla_sft.py --veri sohbet_tr.jsonl ajan_json_tr.jsonl --tok tok_64k.model --ozel ozel_tokenlar.json
            --out sft_veri [--seq 2048] [--sinav tum_sorular.jsonl]"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sablon import Sablon, SablonHatasi, kararli_oran, sablon_kur  # noqa: E402


def satirlar(yollar):
    for y in yollar:
        ad = Path(y).stem
        with open(y, encoding="utf-8") as f:
            for i, l in enumerate(f):
                if l.strip():
                    r = json.loads(l)
                    r.setdefault("id", f"{ad}-{i}")
                    r.setdefault("kaynak", ad)
                    r["_dosya"] = ad
                    yield r


def sizinti_kur(sinav_yollari, n=8):
    kok = Path(__file__).resolve().parents[1] / "degerlendirme" / "sinav_tr"
    sys.path.insert(0, str(kok))
    import sizinti_denetimi as sd  # noqa: E402
    _, gram_sahip, _ = sd.eval_yukle(sinav_yollari, n)

    def bak(r):
        metin = " ".join(str(m.get("content") or "") for m in r["messages"])
        metin += " " + " ".join(json.dumps(c, ensure_ascii=False) for m in r["messages"] for c in (m.get("tool_calls") or []))
        hit = set()
        for g in sd.ngramlar(sd.normallestir(metin), n):
            if g in gram_sahip:
                hit |= gram_sahip[g]
        return hit
    return bak


def paket_tahmini(uzunluklar, seq):
    """İlk-uyan paketlemenin (MaxText first_fit) dizi sayısı için alt sınır + basit açgözlü tahmin."""
    kutular = []
    for L in sorted(uzunluklar, reverse=True):
        for i, b in enumerate(kutular):
            if b + L <= seq:
                kutular[i] += L
                break
        else:
            kutular.append(L)
        if len(kutular) > 200000:
            break
    return len(kutular), math.ceil(sum(uzunluklar) / seq)


def yaz_parquet(kayitlar, klasor: Path, parca: int, maske: int):
    import pyarrow as pa
    import pyarrow.parquet as pq
    klasor.mkdir(parents=True, exist_ok=True)
    for k in range(parca):
        alt = kayitlar[k::parca]
        if not alt:
            continue
        tablo = pa.table({
            "inputs": pa.array([np.asarray(r["ids"], np.int32) for r in alt], type=pa.list_(pa.int32())),
            "targets": pa.array([np.where(np.asarray(r["mask"], bool), np.asarray(r["ids"], np.int32), np.int32(maske))
                                 for r in alt], type=pa.list_(pa.int32())),
            "id": pa.array([r["id"] for r in alt]), "kaynak": pa.array([r["kaynak"] for r in alt]),
        })
        pq.write_table(tablo, klasor / f"part-{k:05d}.parquet", row_group_size=1024)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", nargs="+", required=True)
    ap.add_argument("--ek", nargs="*", default=[])
    ap.add_argument("--tok", required=True)
    ap.add_argument("--ozel", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--val-oran", type=float, default=0.03)
    ap.add_argument("--val-azami", type=int, default=800)
    ap.add_argument("--sistem-oran", type=float, default=0.5, help="sistem mesajı olmayan sohbetlere varsayılan istemi ekleme oranı")
    ap.add_argument("--yalniz-son-asistan", action="store_true", help="çok turlu sohbette yalnız son asistan turu kayba girer")
    ap.add_argument("--sinav", nargs="*", default=[])
    ap.add_argument("--parca", type=int, default=8)
    ap.add_argument("--tohum", type=int, default=20261216)
    ap.add_argument("--azami-ornek", type=int, default=0, help="sınama için: kaynak dosyası başına ilk N satır")
    a = ap.parse_args()
    sab, oz = sablon_kur(a.tok, a.ozel)
    maske = oz["maske"]
    bak = sizinti_kur(a.sinav) if a.sinav else None
    say = Counter(); atilan = Counter(); kaynak_say = Counter(); kesilen = 0
    sizan_soru = Counter()
    kayitlar = []
    dosya_say = Counter()
    for r in satirlar(list(a.veri) + list(a.ek)):
        dosya_say[r["_dosya"]] += 1
        if a.azami_ornek and dosya_say[r["_dosya"]] > a.azami_ornek:
            continue
        say["okunan"] += 1
        if bak is not None:
            hit = bak(r)
            if hit:
                atilan["sizinti"] += 1
                for h in hit:
                    sizan_soru[h] += 1
                continue
        try:
            sistem_ekle = kararli_oran(str(r["id"]), a.tohum) < a.sistem_oran
            msj = sab.mesajlar_hazirla(r, sistem_ekle)
            ids, mask = sab.kodla(msj, azami=a.seq, tum_asistan=not a.yalniz_son_asistan)
            tam, _ = sab.kodla(msj, azami=None, tum_asistan=not a.yalniz_son_asistan)
            if len(tam) > len(ids):
                kesilen += 1
        except SablonHatasi as e:
            atilan[str(e)[:60]] += 1
            continue
        except (KeyError, TypeError, json.JSONDecodeError) as e:
            atilan["bozuk_kayit:" + type(e).__name__] += 1
            continue
        if sum(mask) == 0:
            atilan["kayba_giren_token_yok"] += 1
            continue
        kaynak_say[r["kaynak"]] += 1
        kayitlar.append({"id": str(r["id"]), "kaynak": str(r["kaynak"]), "ids": ids, "mask": mask,
                         "arac": bool(r.get("tools"))})
    # doğrulama ayrımı: kaynak başına aynı oran, kimliğe bağlı (çalıştırmadan bağımsız)
    gruplar = defaultdict(list)
    for r in kayitlar:
        gruplar[r["kaynak"]].append(r)
    toplam = len(kayitlar)
    val_hedef = min(a.val_azami, max(1, int(round(toplam * a.val_oran))))
    train, val = [], []
    for k, g in sorted(gruplar.items()):
        g.sort(key=lambda r: kararli_oran("val:" + r["id"], a.tohum))
        n_val = int(round(val_hedef * len(g) / toplam))
        val += g[:n_val]; train += g[n_val:]
    rnd = random.Random(a.tohum)
    rnd.shuffle(train)
    yaz_parquet(train, a.out / "train", a.parca, maske)
    yaz_parquet(val, a.out / "val", 1, maske)
    uz = np.array([len(r["ids"]) for r in train])
    asis = np.array([sum(r["mask"]) for r in train])
    paket, alt_sinir = paket_tahmini(uz.tolist(), a.seq)
    meta = {
        "seq": a.seq, "maske": maske, "vocab": oz["vocab"], "sep": oz["sep"], "end": oz["end"], "ozel": oz["ozel"],
        "okunan": say["okunan"], "tutulan": toplam, "train": len(train), "val": len(val),
        "atilan": dict(atilan), "sizan_soru_sayisi": len(sizan_soru), "kesilen_cok_turlu": kesilen,
        "kaynak": dict(kaynak_say), "arac_ornek": sum(r["arac"] for r in kayitlar),
        "train_token": int(uz.sum()), "train_asistan_token": int(asis.sum()),
        "asistan_orani": round(float(asis.sum() / max(1, uz.sum())), 4),
        "uzunluk": {"ort": round(float(uz.mean()), 1), "p50": int(np.percentile(uz, 50)), "p95": int(np.percentile(uz, 95)),
                    "azami": int(uz.max())} if len(uz) else {},
        "paketli_dizi_tahmini": paket, "paketli_dizi_alt_sinir": alt_sinir,
        "sistem_oran": a.sistem_oran, "tum_asistan": not a.yalniz_son_asistan, "tohum": a.tohum,
    }
    (a.out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    with open(a.out / "ornekler.txt", "w", encoding="utf-8") as f:
        goster = defaultdict(int)
        for r in train:
            if goster[r["kaynak"]] < 2:
                goster[r["kaynak"]] += 1
                f.write(f"===== {r['kaynak']} {r['id']} ({len(r['ids'])} token, kayba giren {sum(r['mask'])})\n")
                f.write(sab.gorunur(r["ids"], r["mask"]) + "\n\n")
    print("[hazirla] " + json.dumps({k: meta[k] for k in ("okunan", "tutulan", "train", "val", "atilan", "kaynak",
                                                          "train_token", "asistan_orani", "uzunluk", "paketli_dizi_tahmini")},
                                    ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
