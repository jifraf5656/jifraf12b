"""JIFRAF Türkçe sınav seti (degerlendirme/sinav_tr, 4 alan x 100, 4 seçenek): çoktan seçmeli log-olabilirlik ölçümü.
eq1a.secenek_puan ile aynı yöntem (Belebele/XCOPA): bağlam KV önbellekte, her seçenek " "+metin; acc (toplam logp) ve
acc_bayt (bayt başına logp). Alan başına doğruluk, temiz (sızmamış) alt küme, modeller arası eşli bootstrap farkı.
Kullanım: python sinav_tr.py --sorular tum_sorular.jsonl [--temiz temiz.jsonl] --qwen QWEN_DIR --tok TOK --out DIR
            [--pt ad=yol.pt ...] [--moe ad=faz2/checkpoints ...] [--qwen-taban]
  --pt: mt2jif çıktısı (yoğun, eq1a.tohum_yukle), --moe: MaxText faz 2 kaydı (uzman_yuk.model_kur), --qwen-taban: Qwen3-0.6B."""
import argparse, gc, json, os, sys, time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import eq1a  # noqa: E402

HARF = "ABCD"


def ogeler_kur(yol):
    og = []
    for l in open(yol, encoding="utf-8"):
        if not l.strip():
            continue
        r = json.loads(l)
        bag = (f"Metin: {r['pasaj']}\n" if r.get("pasaj") else "") + f"Soru: {r['soru']}\nCevap:"
        sec = [" " + str(r["secenekler"][h]) for h in HARF]
        og.append({"id": r["id"], "alan": r["alan"], "bag": bag, "sec": sec, "y": HARF.index(r["dogru"])})
    return og


def puanla(m, bias, kod, og, ad):
    d, db = [], []
    t0 = time.time()
    for i, o in enumerate(og):
        p = eq1a.secenek_puan(m, bias, kod, o["bag"], o["sec"])
        d.append(int(np.argmax([x[0] for x in p]) == o["y"]))
        db.append(int(np.argmax([x[0] / x[1] for x in p]) == o["y"]))
        if (i + 1) % 100 == 0:
            print(f"[sinav] {ad} {i+1}/{len(og)} acc {np.mean(d):.3f} acc_bayt {np.mean(db):.3f} ({time.time()-t0:.0f} sn)", flush=True)
    return np.array(d), np.array(db)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--sorular", required=True); a.add_argument("--temiz", default=None)
    a.add_argument("--qwen", type=Path, required=True); a.add_argument("--tok", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--pt", nargs="*", default=[]); a.add_argument("--moe", nargs="*", default=[])
    a.add_argument("--qwen-taban", action="store_true")
    a = a.parse_args()
    torch.set_grad_enabled(False)
    torch.set_num_threads(os.cpu_count() or 4)
    a.out.mkdir(parents=True, exist_ok=True)
    og = ogeler_kur(a.sorular)
    temiz = None
    if a.temiz and os.path.exists(a.temiz):
        temiz = {json.loads(l)["id"] for l in open(a.temiz, encoding="utf-8") if l.strip()}
    alanlar = sorted({o["alan"] for o in og})
    maske = {"hepsi": np.ones(len(og), bool), **{al: np.array([o["alan"] == al for o in og]) for al in alanlar}}
    if temiz is not None:
        maske["temiz"] = np.array([o["id"] in temiz for o in og])
    print(f"[sinav] {len(og)} soru, alanlar {alanlar}, temiz {None if temiz is None else int(maske['temiz'].sum())}", flush=True)
    yuk = []
    for s in a.pt:
        ad, y = s.split("=", 1)
        yuk.append((ad, lambda y=y: eq1a.tohum_yukle(argparse.Namespace(qwen=a.qwen, gomme=Path(y), tok=a.tok))))
    for s in a.moe:
        ad, y = s.split("=", 1)

        def _moe(y=y):
            import sentencepiece as spm
            from uzman_yuk import model_kur
            m, bias, *_ = model_kur(y, str(a.qwen), 8)
            sp = spm.SentencePieceProcessor(model_file=str(a.tok))
            return m, bias, eq1a.Kodlayici("sp", sp, sp.bos_id())
        yuk.append((ad, _moe))
    if a.qwen_taban:
        yuk.append(("qwen", lambda: eq1a.qwen_yukle(argparse.Namespace(qwen=a.qwen))))
    sonuc, ham = {}, {}
    for ad, f in yuk:
        t0 = time.time()
        m, bias, kod = f()
        d, db = puanla(m, bias, kod, og, ad)
        del m; gc.collect()
        ham[ad] = {"acc": d.tolist(), "acc_bayt": db.tolist()}
        sonuc[ad] = {k: {"acc": round(float(d[v].mean()), 4), "acc_bayt": round(float(db[v].mean()), 4), "n": int(v.sum())}
                     for k, v in maske.items()}
        sonuc[ad]["sn"] = round(time.time() - t0)
        print(f"[sinav] {ad} " + json.dumps(sonuc[ad], ensure_ascii=False), flush=True)
        json.dump({"sonuc": sonuc, "ham": ham, "id": [o["id"] for o in og]}, open(a.out / "sinav_tr.json", "w"), ensure_ascii=False)
    rng = np.random.default_rng(0)
    adlar = list(ham)
    fark = {}
    for i in range(len(adlar)):
        for j in range(i + 1, len(adlar)):
            x, y = adlar[i], adlar[j]
            for k in ("hepsi", "temiz") if "temiz" in maske else ("hepsi",):
                v = maske[k]
                A, B = np.array(ham[x]["acc"])[v], np.array(ham[y]["acc"])[v]
                idx = rng.integers(0, len(A), (2000, len(A)))
                bs = A[idx].mean(1) - B[idx].mean(1)
                fark[f"{x}-{y}_{k}"] = {"ort": round(float(A.mean() - B.mean()), 4),
                                        "aralik95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]}
    json.dump({"sonuc": sonuc, "fark": fark, "ham": ham, "id": [o["id"] for o in og]}, open(a.out / "sinav_tr.json", "w"), ensure_ascii=False)
    print("[sinav] fark " + json.dumps(fark, ensure_ascii=False), flush=True)
    print("[sinav] bitti", flush=True)


if __name__ == "__main__":
    main()
