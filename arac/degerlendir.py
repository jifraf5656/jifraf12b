"""JIFRAF-2B sohbet (SFT) değerlendirmesi.

Bir ya da daha çok HF dizini (model.safetensors + config.json + logit_bias.npy + tok_64k.model
[+ ozel_tokenlar.json]) üzerinde:

  1. sinav_tr, taban protokolü: "Metin/Soru/Cevap:" bağlamı, seçeneklerin log-olabilirliği
     (sinav_tr.py ile aynı hesap: acc ve bayt başına acc_bayt). Faz 1 ile SFT karşılaştırması bununla.
  2. sinav_tr, sohbet protokolü (yalnız sohbet tokenları olan modelde): soru şablonla kullanıcı
     mesajı olur, asistanın ilk tokenında A/B/C/D harflerinin olasılığı karşılaştırılır.
     "bicim" = tüm sözlükte en olası token bir seçenek harfi mi (talimata uyma oranı).
  3. 50 sohbet: sohbet_50.jsonl istemlerine açgözlü üretim; elle okumak için cikti.md ve
     sohbet_cikti.jsonl (puan sütunu boş).
  4. --val: hazirla_sft.py val parquet'inde yalnız asistan tokenlarındaki ortalama kayıp
     (MaxText'in eval kaybıyla karşılaştırma için).

Kullanım:
  python degerlendir.py --model faz1=/yol/faz1_hf --model sft=/yol/sft_hf \
      --sorular degerlendirme/sinav_tr/tum_sorular.jsonl --temiz temiz.jsonl \
      --sohbet sohbet/sohbet_50.jsonl --out deger_cikti [--val sft_veri/val]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sablon import Sablon, VARSAYILAN_SISTEM, ozel_yukle  # noqa: E402

HARF = ["A", "B", "C", "D"]


# ---------------------------------------------------------------------------- yükleme
class Model:
    def __init__(self, ad: str, yol: Path, cihaz: str, dtype: torch.dtype):
        import sentencepiece as spm
        from transformers import AutoModelForCausalLM

        self.ad, self.yol, self.cihaz = ad, yol, cihaz
        self.m = AutoModelForCausalLM.from_pretrained(str(yol), torch_dtype=dtype).to(cihaz).eval()
        b = yol / "logit_bias.npy"
        self.bias = torch.tensor(np.load(b).astype(np.float32).reshape(-1), device=cihaz) if b.exists() else None
        self.sp = spm.SentencePieceProcessor(model_file=str(yol / "tok_64k.model"))
        oz = yol / "ozel_tokenlar.json"
        if oz.exists():
            o = ozel_yukle(oz)
            self.sab = Sablon(self.sp, o["ozel"], o["sep"])
            self.sep = o["sep"]
        else:  # faz 1 taban modeli: sohbet tokenı yok
            self.sab = None
            self.sep = self.sp.bos_id() if self.sp.bos_id() >= 0 else self.sp.eos_id()
        V = self.m.get_output_embeddings().weight.shape[0]
        if self.bias is not None:
            assert self.bias.numel() == V, (self.bias.numel(), V)

    def kod(self, s: str) -> list[int]:
        return list(self.sp.encode(s))

    def devam(self, baglam: str, s: str) -> list[int]:  # eq1a.Kodlayici.devam ile aynı
        b, t = self.kod(baglam), self.kod(baglam + s)
        if t[:len(b)] == b and len(t) > len(b):
            return t[len(b):]
        return self.kod(s.lstrip(" "))

    @torch.no_grad()
    def logit(self, ids: torch.Tensor, past=None, onbellek=True):
        out = self.m(input_ids=ids.to(self.cihaz), past_key_values=past, use_cache=onbellek)
        lg = out.logits.float()
        if self.bias is not None:
            lg = lg + self.bias
        return lg, out.past_key_values

    @torch.no_grad()
    def dizi_logp(self, baglam: list[int], devamlar: list[list[int]]) -> list[float]:
        """Her devam dizisinin bağlamdan sonraki toplam log-olasılığı (tek toplu ileri geçiş)."""
        uz = max(len(d) for d in devamlar)
        ids = torch.zeros((len(devamlar), len(baglam) + uz), dtype=torch.long)
        for i, d in enumerate(devamlar):
            ids[i, :len(baglam)] = torch.tensor(baglam)
            ids[i, len(baglam):len(baglam) + len(d)] = torch.tensor(d)
        lg, _ = self.logit(ids)  # sağdan dolgu: nedensel dikkatte dolgu öncekileri etkilemez
        lp = torch.log_softmax(lg, -1)
        L = len(baglam)
        out = []
        for i, d in enumerate(devamlar):
            pos = torch.arange(L - 1, L - 1 + len(d))
            out.append(lp[i, pos, torch.tensor(d)].sum().item())
        return out

    @torch.no_grad()
    def uret(self, ids: list[int], azami: int = 256, tekrar_ceza: float = 1.1, dur: set[int] | None = None) -> list[int]:
        """Açgözlü üretim (tekrar cezası CTRL biçiminde). dur'daki token üretilince durur (dahil edilir)."""
        dur = dur or set()
        lg, past = self.logit(torch.tensor([ids]))
        son = lg[0, -1]
        uretilen: list[int] = []
        for _ in range(azami):
            if tekrar_ceza != 1.0 and uretilen:
                g = torch.tensor(sorted(set(uretilen)), device=son.device)
                v = son[g]
                son[g] = torch.where(v > 0, v / tekrar_ceza, v * tekrar_ceza)
            t = int(son.argmax())
            uretilen.append(t)
            if t in dur:
                break
            lg, past = self.logit(torch.tensor([[t]]), past)
            son = lg[0, -1]
        return uretilen


# ---------------------------------------------------------------------------- sinav_tr
def sorular_oku(yol: str) -> list[dict]:
    return [json.loads(l) for l in open(yol, encoding="utf-8") if l.strip()]


def sinav_taban(M: Model, sorular: list[dict], azami: int = 1000):
    d, db = [], []
    for r in sorular:
        bag = (f"Metin: {r['pasaj']}\n" if r.get("pasaj") else "") + f"Soru: {r['soru']}\nCevap:"
        sec = [" " + str(r["secenekler"][h]) for h in HARF]
        dev = [M.devam(bag, s) for s in sec]
        c = [M.sep] + M.kod(bag)
        uz = max(len(x) for x in dev)
        if len(c) + uz > azami:
            c = [M.sep] + c[-(azami - uz - 1):]
        lp = M.dizi_logp(c, dev)
        y = HARF.index(r["dogru"])
        d.append(int(np.argmax(lp) == y))
        db.append(int(np.argmax([x / len(s.encode("utf-8")) for x, s in zip(lp, sec)]) == y))
    return np.array(d), np.array(db)


SOHBET_SORU_TALIMAT = "Yalnızca doğru seçeneğin harfini yaz."


def sohbet_soru_mesaji(r: dict) -> str:
    s = (f"Metin: {r['pasaj']}\n\n" if r.get("pasaj") else "") + f"Soru: {r['soru']}\n"
    s += "\n".join(f"{h}) {r['secenekler'][h]}" for h in HARF)
    return s + "\n\n" + SOHBET_SORU_TALIMAT


@torch.no_grad()
def sinav_sohbet(M: Model, sorular: list[dict], sistem: bool = True):
    harf_ids = []
    for h in HARF:
        t = M.sab.icerik(h)
        harf_ids.append(t[0])
    assert len(set(harf_ids)) == 4, harf_ids
    d, bicim = [], []
    for r in sorular:
        msj = ([{"role": "system", "content": VARSAYILAN_SISTEM}] if sistem else []) + \
              [{"role": "user", "content": sohbet_soru_mesaji(r)}]
        ids = M.sab.istem(msj)
        lg, _ = M.logit(torch.tensor([ids]))
        son = lg[0, -1]
        d.append(int(int(son[harf_ids].argmax()) == HARF.index(r["dogru"])))
        bicim.append(int(int(son.argmax()) in harf_ids))
    return np.array(d), np.array(bicim)


def bootstrap(A: np.ndarray, B: np.ndarray, rng) -> dict:
    idx = rng.integers(0, len(A), (2000, len(A)))
    bs = A[idx].mean(1) - B[idx].mean(1)
    return {"ort": round(float(A.mean() - B.mean()), 4),
            "aralik95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]}


# ---------------------------------------------------------------------------- 50 sohbet
def sohbet_50(M: Model, yol: str, azami: int) -> list[dict]:
    out = []
    for l in open(yol, encoding="utf-8"):
        if not l.strip():
            continue
        r = json.loads(l)
        msj = M.sab.mesajlar_hazirla(r, sistem_ekle=True)
        ids = M.sab.istem(msj)
        t0 = time.time()
        u = M.uret(ids, azami=azami, dur={M.sab.end})
        c = M.sab.coz(u)
        out.append({"id": r["id"], "kategori": r.get("kategori", ""), "istem": r["messages"],
                    "tools": [t.get("function", t).get("name") for t in r.get("tools") or []],
                    "cevap": c["content"], "tool_calls": c.get("tool_calls") or [], "bitti": c["bitti"],
                    "token": len(u), "sn": round(time.time() - t0, 1), "beklenen": r.get("not", ""),
                    "puan": None})
    return out


def md_yaz(sonuclar: dict[str, list[dict]], yol: Path):
    adlar = list(sonuclar)
    sat = ["# JIFRAF-2B sohbet: elle okunacak 50 örnek", "",
           "Her örnek için puan: 0 = yanlış/bozuk, 1 = kısmen, 2 = iyi. Puanı sohbet_cikti.jsonl'deki `puan` alanına "
           "da yazabilirsin.", ""]
    for i, r0 in enumerate(sonuclar[adlar[0]]):
        sat.append(f"## {i+1}. {r0['id']} ({r0['kategori']})")
        for m in r0["istem"]:
            ic = m.get("content") or ""
            if m.get("tool_calls"):
                ic += " " + json.dumps(m["tool_calls"], ensure_ascii=False)
            sat.append(f"**{m['role']}:** {ic}")
        if r0["tools"]:
            sat.append(f"_Araçlar: {', '.join(r0['tools'])}_")
        if r0["beklenen"]:
            sat.append(f"_Beklenen: {r0['beklenen']}_")
        for ad in adlar:
            r = sonuclar[ad][i]
            ek = "" if r["bitti"] else " _(<|end|> gelmedi, kesildi)_"
            sat.append(f"**{ad}:** {r['cevap']}{ek}")
            for c in r["tool_calls"]:
                sat.append(f"  - araç çağrısı: `{json.dumps(c, ensure_ascii=False)}`")
            sat.append("Puan: ___")
        sat.append("")
    yol.write_text("\n".join(sat), encoding="utf-8")


# ---------------------------------------------------------------------------- val kaybı
@torch.no_grad()
def val_kayip(M: Model, dizin: str, maske: int, toplu: int = 1) -> dict:
    import pyarrow.parquet as pq
    toplam, n = 0.0, 0
    satirlar = []
    for f in sorted(glob.glob(os.path.join(dizin, "*.parquet"))):
        t = pq.read_table(f, columns=["inputs", "targets"]).to_pydict()
        satirlar += list(zip(t["inputs"], t["targets"]))
    for i in range(0, len(satirlar), toplu):
        parca = satirlar[i:i + toplu]
        L = max(len(x) for x, _ in parca)
        ids = torch.zeros((len(parca), L), dtype=torch.long)
        hedef = torch.full((len(parca), L), -100, dtype=torch.long)
        for j, (x, y) in enumerate(parca):
            ids[j, :len(x)] = torch.tensor(x)
            y = torch.tensor(y)
            h = torch.where(y != maske, y, torch.full_like(y, -100))
            hedef[j, :len(x) - 1] = h[1:]  # MaxText ShiftData ile aynı kaydırma
        lg, _ = M.logit(ids, onbellek=False)
        k = torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), hedef.reshape(-1).to(lg.device),
                                              ignore_index=-100, reduction="sum")
        toplam += k.item()
        del lg, k
        n += int((hedef != -100).sum())
    return {"kayip": round(toplam / max(n, 1), 4), "token": n}


# ---------------------------------------------------------------------------- ana
def main():
    a = argparse.ArgumentParser()
    a.add_argument("--model", action="append", required=True, help="AD=HF_DIZINI (birden çok verilebilir)")
    a.add_argument("--sorular", default=None)
    a.add_argument("--temiz", default=None, help="temiz.jsonl (sızıntı denetiminden geçen soru id'leri)")
    a.add_argument("--sohbet", default=None, help="sohbet_50.jsonl")
    a.add_argument("--val", default=None, help="hazirla_sft val dizini (parquet)")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--azami-yeni", type=int, default=256)
    a.add_argument("--azami-soru", type=int, default=0, help="hızlı deneme için soru sınırı")
    a.add_argument("--cihaz", default="cuda" if torch.cuda.is_available() else "cpu")
    a.add_argument("--dtype", default="auto", choices=["auto", "float32", "bfloat16", "float16"])
    a = a.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}.get(a.dtype)
    if dtype is None:
        dtype = torch.float16 if a.cihaz == "cuda" else torch.float32
    torch.set_num_threads(max(1, os.cpu_count() or 1))

    sorular = sorular_oku(a.sorular) if a.sorular else []
    if a.azami_soru:
        sorular = sorular[:a.azami_soru]
    maskeler = {"hepsi": np.ones(len(sorular), bool)}
    if a.temiz and os.path.exists(a.temiz):
        temiz = {json.loads(l)["id"] for l in open(a.temiz, encoding="utf-8") if l.strip()}
        maskeler["temiz"] = np.array([r["id"] in temiz for r in sorular])
    elif a.temiz:
        print(f"[deger] UYARI temiz listesi yok: {a.temiz} (yalnız 'hepsi' raporlanır)", flush=True)
    alanlar = sorted({r["alan"] for r in sorular})
    for al in alanlar:
        maskeler[al] = np.array([r["alan"] == al for r in sorular])

    sonuc, ham, sohbetler = {}, {}, {}
    for spec in a.model:
        ad, yol = spec.split("=", 1)
        t0 = time.time()
        M = Model(ad, Path(yol), a.cihaz, dtype)
        s = sonuc[ad] = {}
        if a.val:
            mk = json.load(open(Path(yol) / "ozel_tokenlar.json"))["maske"] if (Path(yol) / "ozel_tokenlar.json").exists() else None
            if mk is not None:
                s["val"] = val_kayip(M, a.val, mk)
                print(f"[deger] {ad} val {s['val']}", flush=True)
        if sorular:
            d, db = sinav_taban(M, sorular)
            ham[f"{ad}/taban"] = d
            s["sinav_taban"] = {k: {"acc": round(float(d[v].mean()), 4), "acc_bayt": round(float(db[v].mean()), 4),
                                    "n": int(v.sum())} for k, v in maskeler.items() if v.any()}
            print(f"[deger] {ad} sinav taban {json.dumps(s['sinav_taban'], ensure_ascii=False)}", flush=True)
            if M.sab is not None:
                d2, bc = sinav_sohbet(M, sorular)
                ham[f"{ad}/sohbet"] = d2
                s["sinav_sohbet"] = {k: {"acc": round(float(d2[v].mean()), 4), "bicim": round(float(bc[v].mean()), 4),
                                         "n": int(v.sum())} for k, v in maskeler.items() if v.any()}
                print(f"[deger] {ad} sinav sohbet {json.dumps(s['sinav_sohbet'], ensure_ascii=False)}", flush=True)
        if a.sohbet and M.sab is not None:
            sohbetler[ad] = sohbet_50(M, a.sohbet, a.azami_yeni)
            n_bit = sum(r["bitti"] for r in sohbetler[ad])
            s["sohbet"] = {"n": len(sohbetler[ad]), "end_ile_biten": n_bit,
                           "arac_cagrisi": sum(bool(r["tool_calls"]) for r in sohbetler[ad]),
                           "gecerli_arac_json": sum(1 for r in sohbetler[ad] for c in r["tool_calls"] if "_bozuk" not in c)}
            print(f"[deger] {ad} sohbet {s['sohbet']}", flush=True)
        s["sn"] = round(time.time() - t0)
        del M
        json.dump({"sonuc": sonuc}, open(a.out / "deger.json", "w"), ensure_ascii=False, indent=1)

    fark = {}
    rng = np.random.default_rng(0)
    anahtar = list(ham)
    for i in range(len(anahtar)):
        for j in range(i + 1, len(anahtar)):
            for k in ("hepsi", "temiz"):
                if k in maskeler:
                    v = maskeler[k]
                    fark[f"{anahtar[i]} - {anahtar[j]} ({k})"] = bootstrap(ham[anahtar[i]][v], ham[anahtar[j]][v], rng)
    json.dump({"sonuc": sonuc, "fark": fark, "id": [r["id"] for r in sorular],
               "ham": {k: v.tolist() for k, v in ham.items()}},
              open(a.out / "deger.json", "w"), ensure_ascii=False, indent=1)
    if sohbetler:
        with open(a.out / "sohbet_cikti.jsonl", "w", encoding="utf-8") as f:
            for ad, rs in sohbetler.items():
                for r in rs:
                    f.write(json.dumps({"model": ad, **r}, ensure_ascii=False) + "\n")
        md_yaz(sohbetler, a.out / "sohbet_cikti.md")
    print("[deger] fark " + json.dumps(fark, ensure_ascii=False), flush=True)
    print(f"[deger] bitti -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
