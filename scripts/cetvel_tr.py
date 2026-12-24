"""Türkçe ölçüm cetveli (BİLGE raporundaki setlerle aynı aile), CPU fp32.

Setler (ana ölçü önceden sabit, raporlar/cetvel_tr_plan.md):
  belebele (900, acc_bayt) | xcopa (500, acc) | arc (ARC-Challenge-TR 1172, acc_bayt) | turblimp (16 olgu x 100 çift, acc)
  sinav (kendi 400 sorumuz, acc_bayt) | mmlu (TurkishMMLU 9 konu x 100 test, acc_bayt + harf puanı)
  hellaswag (HellaSwag-TR 1000/1554, acc_bayt) | piqa (PIQA-TR val 1000/1838, acc) | gsm8k (GSM8K-TR 200/1319, 3 atış, tam eşleşme)
Puanlama eq1a.secenek_puan (bağlam KV önbellekte, logitler float32). Eşitlik: en iyi seçenekle farkı < ESIK (1e-4) olan
seçenekler eşit sayılır, doğru cevap aralarındaysa 1/k puan; eşitlik oranı ayrıca raporlanır (bf16 eşitlik sorunu sağlaması).
Alt örnekler sabit tohumla (0) seçilir: her modelde aynı kimlikler -> eşli bootstrap.
Her (model, set) sonucu OUT/<model>__<set>.json; dosya varsa set atlanır (kaldığı yerden devam).

Kullanım:
  python cetvel_tr.py --ad faz1 --pt faz1.pt --qwen QDIR --tok tok_64k.model --out DIR [--setler a,b] [--sinav DIR]
  python cetvel_tr.py --ad qwen --qwen-taban --qwen QDIR --out DIR
  python cetvel_tr.py --birlestir DIR          (tüm model JSON'larından tablo + eşli farklar -> DIR/cetvel_ozet.json)
Yerel önbellek: JIFRAF_CETVEL_ONBELLEK=<dizin>/<repo>/<dosya> varsa HF yerine o okunur (prova için).
"""
from __future__ import annotations

import argparse
import ast
import gc
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ESIK = 1e-4
SETLER = ("belebele", "xcopa", "arc", "turblimp", "sinav", "mmlu", "hellaswag", "piqa", "gsm8k")
SINIR = {"hellaswag": 1000, "piqa": 1000, "gsm8k": 200, "turblimp_olgu": 100}
ANA = {"belebele": "acc_bayt", "xcopa": "acc", "arc": "acc_bayt", "turblimp": "acc", "sinav": "acc_bayt",
       "mmlu": "acc_bayt", "hellaswag": "acc_bayt", "piqa": "acc", "gsm8k": "em"}
TURBLIMP_OLGU = ("anaphor_agreement", "argument_structure_ditransitive", "argument_structure_transitive", "binding",
                 "determiners", "ellipsis", "irregular_forms", "island_effects", "nominalization", "npi_licensing",
                 "passives", "quantifiers", "relative_clauses", "scrambling", "subject_agreement", "suspended_affixation")
MMLU_KONU = ("Biology", "Chemistry", "Geography", "History", "Mathematics", "Philosophy", "Physics",
             "Religion and Ethics", "Turkish Language and Literature")


# ---------------------------------------------------------------- veri
def indir(repo: str, dosya: str) -> str:
    on = os.environ.get("JIFRAF_CETVEL_ONBELLEK")
    if on and (Path(on) / repo / dosya).exists():
        return str(Path(on) / repo / dosya)
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, dosya, repo_type="dataset")


def _json(repo, dosya):
    p = indir(repo, dosya)
    if dosya.endswith(".jsonl"):
        return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    return json.load(open(p, encoding="utf-8"))


def _orneklem(og: list, n: int | None) -> list:
    if n is None or n >= len(og):
        return og
    idx = np.sort(np.random.default_rng(0).choice(len(og), n, replace=False))
    return [og[i] for i in idx]


def _liste(v):
    return ast.literal_eval(v) if isinstance(v, str) else list(v)


# Her yükleyici: [{"id", "bag", "sec": [" ..."], "y", ("grup")}]  (gsm8k: {"id","soru","cevap"})
def ogeler_arc():
    og = []
    for r in _json("BILGEM-AI/ARC-Challenge-TR", "ARC-Challenge-TR.json"):
        c = r["choices translated"]
        og.append({"id": r.get("id", str(len(og))), "bag": f"Soru: {r['question translated']}\nCevap:",
                   "sec": [" " + t for t in c["text"]], "y": list(c["label"]).index(r["answerKey"])})
    return og


def ogeler_hellaswag(n=SINIR["hellaswag"]):
    og = []
    for r in _json("BILGEM-AI/Hellaswag-TR", "HellaSwag-TR.json"):
        lab = [c["label"] for c in r["choices"]]
        og.append({"id": r["id"], "bag": r["question"], "sec": [" " + c["text"] for c in r["choices"]],
                   "y": lab.index(r["answer"])})
    return _orneklem(og, n)


def ogeler_piqa(n=SINIR["piqa"]):
    og = []
    for i, r in enumerate(_json("BILGEM-AI/PIQA-TR", "data/validation.jsonl")):
        og.append({"id": f"piqa-{i}", "bag": f"Soru: {r['goal_tr']}\nCevap:",
                   "sec": [" " + r["sol1_tr"], " " + r["sol2_tr"]], "y": int(r["label"])})
    return _orneklem(og, n)


def ogeler_mmlu():
    og = []
    for k in MMLU_KONU:
        for i, r in enumerate(_json("AYueksel/TurkishMMLU", f"test/TurkishMMLU_{k}.json")):
            sec = [str(s) for s in _liste(r["choices"])]
            harf = "ABCDE"[:len(sec)]
            og.append({"id": f"{k}-{i}", "grup": k, "bag": f"Soru: {r['question']}\nCevap:", "sec": [" " + s for s in sec],
                       "y": harf.index(r["answer"].strip()),
                       "bag_harf": f"Soru: {r['question']}\n" + "".join(f"{h}) {s}\n" for h, s in zip(harf, sec)) + "Cevap:",
                       "sec_harf": [" " + h for h in harf]})
    return og


def ogeler_turblimp(n=SINIR["turblimp_olgu"]):
    import pandas as pd
    og = []
    for o in TURBLIMP_OLGU:
        d = pd.read_parquet(indir("juletxara/turblimp", f"data/{o}-00000-of-00001.parquet")).to_dict("records")
        for r in _orneklem(d, n):
            og.append({"id": f"{o}-{r.get('item_id', len(og))}", "grup": o, "bag": "",
                       "sec": [r["sentence_good"], r["sentence_bad"]], "y": 0})
    return og


def ogeler_belebele():
    import eq1a
    from datasets import load_dataset
    d = load_dataset("facebook/belebele", "tur_Latn", split="test")
    return [{"id": f"bb-{i}", **dict(zip(("bag", "sec", "y"), o))} for i, o in enumerate(eq1a.veri_belebele(len(d)))]


def ogeler_xcopa():
    import eq1a
    return [{"id": f"xc-{i}", **dict(zip(("bag", "sec", "y"), o))} for i, o in enumerate(eq1a.veri_xcopa(500))]


def ogeler_sinav(dizin):
    import sinav_tr
    og = sinav_tr.ogeler_kur(os.path.join(dizin, "tum_sorular.jsonl"))
    for o in og:
        o["grup"] = o.pop("alan")
    return og


def gsm_sayi(t: str) -> str | None:
    if "####" in t:
        t = t.split("####")[-1]
    s = re.findall(r"-?\d[\d.,]*", t.replace("\u00a0", ""))
    if not s:
        return None
    x = s[0] if "####" in t else s[-1]
    x = x.rstrip(".,")
    x = x.replace(",", ".") if re.fullmatch(r"-?\d+,\d{1,2}", x) else x.replace(",", "")
    if x.count(".") == 1 and len(x.split(".")[1]) == 3:      # Türkçe binlik ayırıcı 1.250
        x = x.replace(".", "")
    try:
        return str(int(float(x))) if float(x) == int(float(x)) else str(float(x))
    except ValueError:
        return None


def ogeler_gsm8k(n=SINIR["gsm8k"]):
    test = _json("BILGEM-AI/GSM8K-TR", "test_translated.json")["data"]
    try:
        egit = _json("BILGEM-AI/GSM8K-TR", "train_translated.json")
        egit = egit["data"] if isinstance(egit, dict) else egit
        atis, test_disi = egit[:3], test
    except Exception as e:                                       # noqa: BLE001
        print("[gsm8k] train yok, atışlar testin ilk 3'ünden:", repr(e)[:100], flush=True)
        atis, test_disi = test[:3], test[3:]
    on = "".join(f"Soru: {r['question translated']}\nCevap: {r['answer translated']}\n\n" for r in atis)
    og = [{"id": f"gsm-{i}", "istem": on + f"Soru: {r['question translated']}\nCevap:", "cevap": gsm_sayi(str(r["gold_answer"]))}
          for i, r in enumerate(test_disi)]
    return _orneklem(og, n)


# ---------------------------------------------------------------- puan
def karar(puan: np.ndarray, y: int) -> tuple[float, int]:
    """(puan: 1, 0 ya da eşitlikte 1/k), eşitlik bayrağı."""
    es = np.flatnonzero(puan >= puan.max() - ESIK)
    return (1.0 / len(es) if y in es else 0.0), int(len(es) > 1)


def secmeli(m, bias, kod, og, ad, set_ad):
    import eq1a
    satir = []
    t0 = time.time()
    for i, o in enumerate(og):
        p = eq1a.secenek_puan(m, bias, kod, o["bag"], o["sec"])
        top = np.array([x[0] for x in p]); bay = np.array([x[0] / max(x[1], 1) for x in p])
        a, ea = karar(top, o["y"]); b, eb = karar(bay, o["y"])
        s = {"id": o["id"], "acc": a, "acc_bayt": b, "es": ea, "es_bayt": eb}
        if "grup" in o:
            s["grup"] = o["grup"]
        if "bag_harf" in o:
            ph = eq1a.secenek_puan(m, bias, kod, o["bag_harf"], o["sec_harf"])
            s["acc_harf"], s["es_harf"] = karar(np.array([x[0] for x in ph]), o["y"])
        satir.append(s)
        if (i + 1) % 100 == 0:
            print(f"[{set_ad}] {ad} {i+1}/{len(og)} acc {np.mean([r['acc'] for r in satir]):.3f} "
                  f"acc_bayt {np.mean([r['acc_bayt'] for r in satir]):.3f} ({time.time()-t0:.0f} sn)", flush=True)
    return satir


def gsm_uret(m, bias, kod, istem, n=200):
    import torch
    from jifraf12b.model import KVCache
    ids = [kod.sep] + kod(istem)
    cache = KVCache(m.n_apps)
    h = m.hidden(torch.tensor([ids]), cache, 0)
    yeni, L = [], len(ids)
    for _ in range(n):
        lg = m.final_logits(h[:, -1:]).float()[0, -1]
        if bias is not None:
            lg = lg + bias
        t = int(lg.argmax())
        if t == kod.sep:
            break
        yeni.append(t)
        if len(yeni) % 8 == 0 and ("\n\n" in kod.coz(yeni) or "Soru:" in kod.coz(yeni)):
            break
        h = m.hidden(torch.tensor([[t]]), cache, L)
        L += 1
    return re.split(r"\n\n|Soru:", kod.coz(yeni))[0]


def gsm(m, bias, kod, og, ad):
    satir, t0 = [], time.time()
    for i, o in enumerate(og):
        c = gsm_uret(m, bias, kod, o["istem"])
        satir.append({"id": o["id"], "em": float(gsm_sayi(c) == o["cevap"] and o["cevap"] is not None), "cikti": c[-300:]})
        if (i + 1) % 20 == 0:
            print(f"[gsm8k] {ad} {i+1}/{len(og)} em {np.mean([r['em'] for r in satir]):.3f} ({time.time()-t0:.0f} sn)", flush=True)
    return satir


def ozet(satir: list[dict]) -> dict:
    o = {"n": len(satir)}
    for k in ("acc", "acc_bayt", "acc_harf", "em", "es", "es_bayt", "es_harf"):
        v = [r[k] for r in satir if k in r]
        if v:
            o[k] = round(float(np.mean(v)), 4)
    gr = sorted({r["grup"] for r in satir if "grup" in r})
    if gr:
        o["grup"] = {g: round(float(np.mean([r.get("acc_bayt", r.get("acc")) for r in satir if r.get("grup") == g])), 4)
                     for g in gr}
    return o


# ---------------------------------------------------------------- model
def model_yukle(a):
    import eq1a
    if a.qwen_taban:
        return eq1a.qwen_yukle(argparse.Namespace(qwen=a.qwen))
    if a.rastgele:                                            # yerel prova: küçük rastgele model + SP sözlük
        import sentencepiece as spm
        import torch
        from jifraf12b.config import JifrafConfig as ModelConfig
        from jifraf12b.model import JifrafLM
        sp = spm.SentencePieceProcessor(model_file=str(a.tok))
        torch.manual_seed(0)
        cfg = ModelConfig(**{**json.loads(a.rastgele), "vocab_size": sp.get_piece_size()})
        return JifrafLM(cfg).eval(), None, eq1a.Kodlayici("sp", sp, sp.bos_id())
    return eq1a.tohum_yukle(argparse.Namespace(qwen=a.qwen, gomme=Path(a.pt), tok=a.tok))


def kos(a):
    import torch
    torch.set_grad_enabled(False)
    torch.set_num_threads(os.cpu_count() or 4)
    a.out.mkdir(parents=True, exist_ok=True)
    setler = [s for s in (a.setler.split(",") if a.setler else SETLER) if s]
    kalan = [s for s in setler if not (a.out / f"{a.ad}__{s}.json").exists()]
    print(f"[cetvel] {a.ad}: kalan setler {kalan}", flush=True)
    if not kalan:
        return
    m, bias, kod = model_yukle(a)
    bitis = float(os.environ.get("JIFRAF_CETVEL_BITIS", "inf"))   # Kaggle 12 sa sınırı: yeni sete başlama son anı (epoch)
    for s in kalan:
        if time.time() > bitis:
            print(f"[cetvel] süre doldu, kalan {s}... sonraki sürümde (çıktı girdi olarak) devam", flush=True)
            break
        t0 = time.time()
        try:
            if s == "gsm8k":
                og = ogeler_gsm8k(a.gsm_n)
                satir = gsm(m, bias, kod, og, a.ad)
            else:
                og = ogeler_sinav(a.sinav) if s == "sinav" else globals()[f"ogeler_{s}"]()
                if a.azami:
                    og = og[:a.azami]
                satir = secmeli(m, bias, kod, og, a.ad, s)
        except Exception as e:                                   # noqa: BLE001  bir set düşerse diğerleri sürsün
            print(f"[cetvel] {a.ad} {s} DÜŞTÜ: {e!r}"[:400], flush=True)
            continue
        o = ozet(satir)
        o["sn"] = round(time.time() - t0)
        o["ana"] = ANA[s]
        json.dump({"model": a.ad, "set": s, "ozet": o, "satir": satir}, open(a.out / f"{a.ad}__{s}.json", "w"),
                  ensure_ascii=False)
        print(f"[cetvel] {a.ad} {s}: {json.dumps({k: v for k, v in o.items() if k != 'grup'}, ensure_ascii=False)}", flush=True)
    del m; gc.collect()


def birlestir(dizin: Path):
    tablo, ham = {}, {}
    for f in sorted(dizin.glob("*__*.json")):
        j = json.load(open(f, encoding="utf-8"))
        if not (isinstance(j, dict) and {"set", "model", "ozet", "satir"} <= set(j)):
            continue                                            # girdi klasöründen gelen başka JSON
        tablo.setdefault(j["set"], {})[j["model"]] = j["ozet"]
        ham.setdefault(j["set"], {})[j["model"]] = {r["id"]: r for r in j["satir"]}
    rng = np.random.default_rng(0)
    fark = {}
    for s, mm in ham.items():
        k = ANA[s]
        adlar = sorted(mm)
        for i in range(len(adlar)):
            for j in range(i + 1, len(adlar)):
                x, y = adlar[i], adlar[j]
                ort = sorted(set(mm[x]) & set(mm[y]))
                if not ort:
                    continue
                A = np.array([mm[x][q][k] for q in ort]); B = np.array([mm[y][q][k] for q in ort])
                idx = rng.integers(0, len(A), (2000, len(A)))
                bs = A[idx].mean(1) - B[idx].mean(1)
                fark[f"{s}:{x}-{y}"] = {"ort": round(float(A.mean() - B.mean()), 4), "n": len(ort),
                                       "aralik95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]}
    json.dump({"tablo": tablo, "fark": fark, "ana": ANA, "esik": ESIK}, open(dizin / "cetvel_ozet.json", "w"),
              ensure_ascii=False, indent=1)
    modeller = sorted({m for v in tablo.values() for m in v})
    print("set | " + " | ".join(modeller))
    for s in SETLER:
        if s in tablo:
            print(f"{s} ({ANA[s]}) | " + " | ".join(str(tablo[s].get(m, {}).get(ANA[s], "-")) for m in modeller))
    for k, v in fark.items():
        print(k, v)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ad"); p.add_argument("--pt"); p.add_argument("--qwen", type=Path); p.add_argument("--tok", type=Path)
    p.add_argument("--qwen-taban", action="store_true"); p.add_argument("--rastgele", default=None, help="prova: ModelConfig JSON")
    p.add_argument("--out", type=Path); p.add_argument("--setler", default=None); p.add_argument("--sinav", default=None)
    p.add_argument("--gsm-n", type=int, default=SINIR["gsm8k"]); p.add_argument("--azami", type=int, default=0, help="prova: set başı öğe")
    p.add_argument("--birlestir", type=Path, default=None)
    a = p.parse_args()
    if a.birlestir:
        birlestir(a.birlestir)
    else:
        kos(a)


if __name__ == "__main__":
    main()
