"""Hesap aracı (P0/P1): küçük model hesabı metinde yapmasın, tek satırlık ifade yazsın, ifadeyi biz hesaplayalım.

Dayanak: "Looped Weight-Space Programming" (arXiv 2612.41432): LLM algoritmayı açıklar ama metinde yürütemez;
yürütmeyi modelin dışına taşı. 2B SFT v2 sohbet modunda matematik 0,29 (şansa yakın), araç JSON biçimi oturmuş.

Araç: hesap {"ifade": "..."}
  - Sayılar, + - * / // % ** ( ), Türkçe ondalık virgül (0,9), × ÷ ^ √ işaretleri
  - fonksiyonlar: kok/sqrt, ekok/lcm, ebob/gcd, yuvarla/round, abs, min, max, fakt/factorial, kombin/comb, perm
  - tek bilinmeyenli doğrusal denklem: "6*x+36 = x+126" -> x
Ölçümler (her model): dogrudan_0 (harf logit, örneksiz), dogrudan_az (aynı örneklerle, araçsız),
arac_cagri / arac_gecerli / arac_eslesme (hesap sonucu doğru seçeneğin sayısına eşit mi) / arac_aktarma
(araç sonucundan sonra harf logit), alt_tur kırılımı.
Kullanım: python hesap_araci.py --sorular matematik.jsonl --out cikti/ --jifraf ad=HF_DIZINI ... [--qwen Qwen/Qwen3-0.6B]
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import operator
import re
import sys
import time
from fractions import Fraction
from pathlib import Path

HARF = ["A", "B", "C", "D"]
ARAC = {"type": "function", "function": {
    "name": "hesap",
    "description": "Sayısal ifadeyi kesin hesaplar. Tek bilinmeyenli doğrusal denklemde x'i bulur (ör. '3*x+5 = 20').",
    "parameters": {"type": "object", "properties": {"ifade": {"type": "string", "description": "ör. '800*0.9*1.5', 'kok(3**2+4**2)', 'ekok(4, 6)'"}},
                   "required": ["ifade"]}}}
ARAC_TALIMAT = "Önce hesap aracını çağır, araç sonucuna göre yalnızca doğru seçeneğin harfini yaz."
DOGRUDAN_TALIMAT = "Yalnızca doğru seçeneğin harfini yaz."

# Örnekler sınav şablonlarından (yüzde, ters orantı, denklem, hız, EKOK, geometri, olasılık, dizi, yaş, ortalama, faiz)
# bilinçli olarak farklı bağlamda: birim fiyat, kesirli denklem, alan.
ORNEKLER = [
    {"soru": "Kilosu 45 TL olan elmadan 6 kilo, kilosu 30 TL olan armuttan 4 kilo alan biri toplam kaç TL öder?",
     "secenekler": {"A": "390 TL", "B": "300 TL", "C": "270 TL", "D": "120 TL"}, "dogru": "A", "ifade": "45*6 + 30*4"},
    {"soru": "Bir sayının yarısının 7 eksiği 13'tür. Bu sayı kaçtır?",
     "secenekler": {"A": "12", "B": "40", "C": "20", "D": "26"}, "dogru": "B", "ifade": "x/2 - 7 = 13"},
    {"soru": "Bir kenarı 2,5 metre olan kare biçimindeki bir halının alanı kaç metrekaredir?",
     "secenekler": {"A": "10", "B": "5", "C": "6,25", "D": "7,5"}, "dogru": "C", "ifade": "2,5**2"},
]

# ----------------------------------------------------------------------------- güvenli hesap
_OP = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
       ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_FN = {"kok": math.sqrt, "sqrt": math.sqrt, "karekok": math.sqrt, "ekok": math.lcm, "lcm": math.lcm,
       "ebob": math.gcd, "gcd": math.gcd, "yuvarla": round, "round": round, "abs": abs, "min": min, "max": max,
       "fakt": math.factorial, "factorial": math.factorial, "kombin": math.comb, "comb": math.comb, "perm": math.perm}


def _tamsayi(v):
    return int(v) if isinstance(v, float) and v.is_integer() else v


def _deg(n, x=None):
    if isinstance(n, ast.Expression):
        return _deg(n.body, x)
    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
        return n.value
    if isinstance(n, ast.Name) and n.id == "x" and x is not None:
        return x
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
        v = _deg(n.operand, x)
        return -v if isinstance(n.op, ast.USub) else v
    if isinstance(n, ast.BinOp) and type(n.op) in _OP:
        a, b = _deg(n.left, x), _deg(n.right, x)
        if isinstance(n.op, ast.Pow) and (abs(b) > 64 or abs(a) > 1e6):
            raise ValueError("üs çok büyük")
        return _OP[type(n.op)](a, b)
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id.lower() in _FN and not n.keywords:
        args = [_deg(a, x) for a in n.args]
        f = n.func.id.lower()
        if f in ("ekok", "lcm", "ebob", "gcd", "fakt", "factorial", "kombin", "comb", "perm"):
            args = [int(_tamsayi(a)) for a in args]
            if f in ("fakt", "factorial") and args[0] > 50:
                raise ValueError("faktöriyel çok büyük")
        return _FN[f](*args)
    raise ValueError(f"izin verilmeyen öğe: {type(n).__name__}")


def normalle(s: str) -> str:
    s = str(s).strip().strip("`").strip()
    s = s.replace("×", "*").replace("·", "*").replace("÷", "/").replace("^", "**").replace("−", "-").replace("–", "-")
    s = re.sub(r"√\s*\(", "kok(", s)
    s = re.sub(r"√\s*(\d+(?:[.,]\d+)?)", r"kok(\1)", s)
    s = re.sub(r"(?<![\d.])([1-9]\d{0,2}(?:\.\d{3})+)(?![\d.])", lambda m: m.group(1).replace(".", ""), s)  # 25.000 -> 25000
    s = re.sub(r"(\d),(\d)", r"\1.\2", s)                 # 0,9 -> 0.9 (ondalık virgül); ekok(4, 6) boşluklu kalır
    s = re.sub(r"%\s*(\d+(?:\.\d+)?)", r"(\1/100)", s)   # %10 -> (10/100)
    s = re.sub(r"(\d)\s*%", r"\1/100", s)                # 10% -> 10/100
    s = s.replace("²", "**2").replace("³", "**3")
    s = re.sub(r"(?<![A-Za-z_])[a-wyzA-WYZ](?![A-Za-z_(])", "x", s)  # tek harfli bilinmeyen (k, n, 4k) -> x
    s = re.sub(r"(\d)\s*x\b", r"\1*x", s)                 # 6x -> 6*x
    s = re.sub(r"(\d|\))\s*\(", r"\1*(", s)              # 3(k+4), (a)(b) -> çarpım
    return s


def hesapla(ifade: str):
    s = normalle(ifade)
    if len(s) > 200:
        raise ValueError("ifade çok uzun")
    if s.count("=") == 1:
        sol, sag = s.split("=")
        ts, tr = ast.parse(sol.strip(), mode="eval"), ast.parse(sag.strip(), mode="eval")
        f = lambda v: _deg(ts, v) - _deg(tr, v)
        f0, f1 = f(0.0), f(1.0)
        if abs(f1 - f0) < 1e-12:
            raise ValueError("x'e bağlı değil")
        v = -f0 / (f1 - f0)
        if abs(f(v + 3.0) - (f0 + (f1 - f0) * (v + 3.0))) > 1e-6 * (1 + abs(f0)):
            raise ValueError("doğrusal değil")
        return _tamsayi(round(v, 10))
    v = _deg(ast.parse(s, mode="eval"))
    return _tamsayi(round(float(v), 10)) if isinstance(v, float) else v


def tr_sayi(v, ondalik: int = 4) -> str:
    """Türkçe sayı yazımı: binlik nokta, ondalık virgül (1080 -> 1.080, 5.3333 -> 5,3333)."""
    v = _tamsayi(round(float(v), ondalik)) if isinstance(v, float) else v
    if isinstance(v, int) or (isinstance(v, float) and v.is_integer()):
        return f"{int(v):,}".replace(",", ".")
    tam, kes = f"{v:.{ondalik}f}".rstrip("0").split(".")
    return f"{int(tam):,}".replace(",", ".") + "," + kes if tam not in ("-0",) else "-0," + kes


def sonuc_metni(v) -> str:
    """Araç çıktısı: Türkçe sayı yazımı (P0'da '1080' ile '1.080 TL' seçeneği eşleşmedi, v3 aktarma kaybının bir nedeni)."""
    return tr_sayi(v)


def secenek_sayisi(m: str):
    m = m.strip()
    k = re.fullmatch(r"(-?\d+)\s*/\s*(\d+)", m)
    if k:
        return float(Fraction(int(k.group(1)), int(k.group(2))))
    k = re.search(r"-?\d[\d.]*(?:,\d+)?", m)
    if not k:
        return None
    t = k.group(0)
    t = re.sub(r"\.(?=\d{3}(?:\D|$))", "", t).replace(",", ".")
    try:
        return float(t)
    except ValueError:
        return None


def eslesen_harf(v, secenekler: dict):
    if v is None:
        return None
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    en, enh = None, None
    for h in HARF:
        s = secenek_sayisi(secenekler[h])
        if s is None:
            continue
        d = abs(s - v) / max(1.0, abs(s))
        if en is None or d < en:
            en, enh = d, h
    return enh if en is not None and en < 0.006 else None  # 5,33 ≈ 16/3 gibi yuvarlamaya pay


# ----------------------------------------------------------------------------- mesajlar
def soru_metni(r: dict, talimat: str) -> str:
    return f"Soru: {r['soru']}\n" + "\n".join(f"{h}) {r['secenekler'][h]}" for h in HARF) + "\n\n" + talimat


def ornek_mesajlari(arac: bool) -> list[dict]:
    m = []
    for i, o in enumerate(ORNEKLER):
        m.append({"role": "user", "content": soru_metni(o, ARAC_TALIMAT if arac else DOGRUDAN_TALIMAT)})
        if arac:
            m.append({"role": "assistant", "content": "", "tool_calls": [
                {"id": f"c{i}", "type": "function", "function": {"name": "hesap", "arguments": {"ifade": o["ifade"]}}}]})
            m.append({"role": "tool", "content": sonuc_metni(hesapla(o["ifade"]))})
        m.append({"role": "assistant", "content": o["dogru"]})
    return m


def cagri_ifadesi(cagrilar: list) -> str | None:
    for c in cagrilar:
        if not isinstance(c, dict) or "_bozuk" in c:
            continue
        arg = c.get("arguments", c.get("parameters", {}))
        if isinstance(arg, str):
            try:
                arg = json.loads(arg)
            except json.JSONDecodeError:
                return arg
        if isinstance(arg, dict):
            for k in ("ifade", "expression", "expr"):
                if k in arg:
                    return str(arg[k])
            if len(arg) == 1:
                return str(next(iter(arg.values())))
    return None


# ----------------------------------------------------------------------------- model sarmalayıcıları
class JifrafSar:
    """degerlendir.Model + sablon.Sablon (SFT çıktısı: tok_64k.model, ozel_tokenlar.json, logit_bias.npy)."""

    def __init__(self, ad, yol, cihaz, dtype):
        import torch
        from degerlendir import Model
        from sablon import VARSAYILAN_SISTEM
        self.torch = torch
        self.M = Model(ad, Path(yol), cihaz, dtype)
        self.sistem = VARSAYILAN_SISTEM
        self.harf = [self.M.sab.icerik(h)[0] for h in HARF]
        assert len(set(self.harf)) == 4

    def _msj(self, mesajlar, arac):
        sis = self.M.sab.arac_sistemi(self.sistem, [ARAC]) if arac else self.sistem
        return [{"role": "system", "content": sis}] + mesajlar

    def harf_logit(self, mesajlar, arac):
        ids = self.M.sab.istem(self._msj(mesajlar, arac))
        lg, _ = self.M.logit(self.torch.tensor([ids]))
        son = lg[0, -1]
        return int(son[self.harf].argmax()), int(son.argmax()) in self.harf

    def uret(self, mesajlar, arac, azami=96, sicaklik=0.0, gen=None):
        ids = self.M.sab.istem(self._msj(mesajlar, arac))
        dur = {self.M.sab.end, self.M.sab.ozel["<|/tool_call|>"]}
        if sicaklik <= 0:
            out = self.M.uret(ids, azami=azami, tekrar_ceza=1.0, dur=dur)
        else:
            torch = self.torch
            lg, past = self.M.logit(torch.tensor([ids]))
            son, out = lg[0, -1], []
            for _ in range(azami):
                t = int(torch.multinomial(torch.softmax(son / sicaklik, -1), 1, generator=gen).item())
                out.append(t)
                if t in dur:
                    break
                lg, past = self.M.logit(torch.tensor([[t]]), past)
                son = lg[0, -1]
        c = self.M.sab.coz(out)
        return c["content"], c["tool_calls"], self.M.sp.decode([t for t in out if t not in self.M.sab.ozel_kume])


class QwenSar:
    """Ham HF sohbet modeli (Qwen3-0.6B): kendi sohbet şablonu ve <tool_call> biçimi, düşünme kapalı."""

    def __init__(self, ad, yol, cihaz, dtype):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.cihaz = torch, cihaz
        self.tok = AutoTokenizer.from_pretrained(yol)
        self.m = AutoModelForCausalLM.from_pretrained(yol, torch_dtype=dtype).to(cihaz).eval()
        self.sistem = "Sen Türkçe konuşan yardımcı bir asistansın. Doğru ve özlü cevap ver."
        self.harf = [self.tok.encode(h, add_special_tokens=False)[0] for h in HARF]
        assert len(set(self.harf)) == 4

    def _ids(self, mesajlar, arac):
        msj = [{"role": "system", "content": self.sistem}] + [
            ({**m, "tool_calls": [{"type": "function", "function": {"name": c["function"]["name"], "arguments": c["function"]["arguments"]}}
                                  for c in m["tool_calls"]]} if m.get("tool_calls") else m) for m in mesajlar]
        s = self.tok.apply_chat_template(msj, tools=[ARAC] if arac else None, add_generation_prompt=True,
                                         tokenize=False, enable_thinking=False)
        return self.tok(s, return_tensors="pt", add_special_tokens=False).input_ids.to(self.cihaz)

    def harf_logit(self, mesajlar, arac):
        with self.torch.no_grad():
            son = self.m(self._ids(mesajlar, arac)).logits[0, -1].float()
        return int(son[self.harf].argmax()), int(son.argmax()) in self.harf

    def uret(self, mesajlar, arac, azami=96):
        ids = self._ids(mesajlar, arac)
        with self.torch.no_grad():
            out = self.m.generate(ids, max_new_tokens=azami, do_sample=False, pad_token_id=self.tok.eos_token_id)
        metin = self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=False)
        cagrilar = []
        for blok in re.findall(r"<tool_call>(.*?)(?:</tool_call>|$)", metin, flags=re.S):
            try:
                cagrilar.append(json.loads(blok.strip()))
            except json.JSONDecodeError:
                cagrilar.append({"_bozuk": blok.strip()})
        temiz = re.sub(r"<tool_call>.*?(</tool_call>|$)", "", metin, flags=re.S)
        temiz = re.sub(r"<[^>]+>", "", temiz).strip()
        return temiz, cagrilar, metin


# ----------------------------------------------------------------------------- değerlendirme
def degerlendir(S, sorular: list[dict], az_ornek: bool = True) -> tuple[dict, list[dict]]:
    o_ar, o_dg = (ornek_mesajlari(True), ornek_mesajlari(False)) if az_ornek else ([], [])
    kayit = []
    for r in sorular:
        y = HARF.index(r["dogru"])
        k = {"id": r["id"], "alt_tur": r["alt_tur"], "dogru": r["dogru"]}
        p0, b0 = S.harf_logit([{"role": "user", "content": soru_metni(r, DOGRUDAN_TALIMAT)}], arac=False)
        pa, _ = S.harf_logit(o_dg + [{"role": "user", "content": soru_metni(r, DOGRUDAN_TALIMAT)}], arac=False)
        k.update(dogrudan_0=int(p0 == y), bicim_0=int(b0), dogrudan_az=int(pa == y))
        u = {"role": "user", "content": soru_metni(r, ARAC_TALIMAT)}
        metin, cagrilar, ham = S.uret(o_ar + [u], arac=True)
        ifade = cagri_ifadesi(cagrilar)
        k.update(cagri=int(ifade is not None), ham=ham[:300], ifade=ifade)
        deger, hata = None, None
        if ifade is not None:
            try:
                deger = hesapla(ifade)
            except Exception as e:  # noqa: BLE001
                hata = f"{type(e).__name__}: {e}"[:120]
        k.update(gecerli=int(deger is not None), deger=None if deger is None else sonuc_metni(deger), hata=hata)
        es = eslesen_harf(deger, r["secenekler"])
        k["eslesme"] = int(es == r["dogru"])
        if ifade is not None:
            sonuc = sonuc_metni(deger) if deger is not None else f"Hata: {hata}"
            mc = [{"role": "assistant", "content": "", "tool_calls": [
                {"id": "c", "type": "function", "function": {"name": "hesap", "arguments": {"ifade": ifade}}}]},
                  {"role": "tool", "content": sonuc}]
            pk, _ = S.harf_logit(o_ar + [u] + mc, arac=True)
        else:  # araç çağrılmadı: modelin kendi cevabı (ilk harf) ya da harf logiti
            pk = HARF.index(metin.strip()[:1]) if metin.strip()[:1] in HARF else None
            if pk is None:
                pk, _ = S.harf_logit(o_ar + [u], arac=True)
        k["aktarma"] = int(pk == y)
        kayit.append(k)
    n = len(kayit)
    ozet = {a: round(sum(k[a] for k in kayit) / n, 4) for a in
            ("dogrudan_0", "bicim_0", "dogrudan_az", "cagri", "gecerli", "eslesme", "aktarma")}
    ozet["n"] = n
    turler = sorted({k["alt_tur"] for k in kayit})
    ozet["alt_tur"] = {t: {a: round(sum(k[a] for k in kayit if k["alt_tur"] == t) / sum(1 for k in kayit if k["alt_tur"] == t), 2)
                           for a in ("dogrudan_az", "eslesme", "aktarma")} for t in turler}
    return ozet, kayit


def _sayi(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def karsi_olgusal(S, sorular, kayit, az_ornek=True, tohum=20261227):
    """2612.20295 fikri: modelin kendi ilk çağrısı sabit, araç sonucu değişir: gerçek / boş / yanlış seçenek / seçenek dışı yanlış.
    Ölçüm: koşul başına acc; yanlış seçenekte takip oranı (şans ~1/3); eşleşen/eşleşmeyen sorulara bölünmüş."""
    import random
    o_ar = ornek_mesajlari(True) if az_ornek else []
    sonuc = []
    for r, k in zip(sorular, kayit):
        if not k.get("ifade"):
            continue
        R = random.Random(f"{tohum}:{r['id']}")
        y = HARF.index(r["dogru"])
        yanlis_h = R.choice([h for h in HARF if h != r["dogru"]])
        yv = secenek_sayisi(r["secenekler"][yanlis_h])
        gercek = k["deger"] if k["deger"] is not None else f"Hata: {k['hata']}"
        dv = _sayi(hesapla(k["ifade"])) if k["deger"] is not None else None
        disi = sonuc_metni(round((dv if dv else (yv or 7)) * 1.37 + 1, 2))
        kos = {"gercek": gercek, "bos": "", "yanlis_secenek": sonuc_metni(yv) if yv is not None else "0", "yanlis_disi": disi}
        u = {"role": "user", "content": soru_metni(r, ARAC_TALIMAT)}
        mc = lambda c: [{"role": "assistant", "content": "", "tool_calls": [
            {"id": "c", "type": "function", "function": {"name": "hesap", "arguments": {"ifade": k["ifade"]}}}]},
                        {"role": "tool", "content": c}]
        z = {"id": r["id"], "eslesen": k["eslesme"], "dogrudan_az": k["dogrudan_az"]}
        for ad, c in kos.items():
            p, _ = S.harf_logit(o_ar + [u] + mc(c), arac=True)
            z[ad] = int(p == y)
            if ad == "yanlis_secenek":
                z["takip"] = int(HARF[p] == yanlis_h)
        sonuc.append(z)
    n = len(sonuc)
    oz = {"n": n}
    for grup, f in (("hepsi", lambda z: True), ("eslesen", lambda z: z["eslesen"] == 1), ("eslesmeyen", lambda z: z["eslesen"] == 0)):
        g = [z for z in sonuc if f(z)]
        if g:
            oz[grup] = {a: round(sum(z[a] for z in g) / len(g), 3) for a in ("gercek", "bos", "yanlis_secenek", "takip", "yanlis_disi", "dogrudan_az")}
            oz[grup]["n"] = len(g)
    return oz, sonuc


def dogrulama(S, sorular, az_ornek=True, k=4, sicaklik=0.7, tohum=20261227):
    """2612.27703 fikri (modelsiz sayı denetimi), maliyet eşit k örnek:
    - oz_tutarlilik (ADİL, seçeneğe bakmaz): k örnek çağrı, geçerli değerlerin çoğunluk oyu -> harf logiti.
    - secenek_bilgili (best-of-k): değeri bir seçenekle eşleşen ilk örnek; eşleşen yoksa greedy. Kehanet sınırı, ayrı raporlanır."""
    import collections
    import torch
    gen = torch.Generator(device=S.M.cihaz if hasattr(S, "M") else "cpu").manual_seed(tohum)
    o_ar = ornek_mesajlari(True) if az_ornek else []
    say = {"oz_tutarlilik": 0, "secenek_bilgili": 0, "greedy": 0}
    n = 0
    for r in sorular:
        y = HARF.index(r["dogru"])
        u = {"role": "user", "content": soru_metni(r, ARAC_TALIMAT)}
        adaylar = []
        for i in range(k):
            _, cag, _ = S.uret(o_ar + [u], arac=True, sicaklik=0.0 if i == 0 else sicaklik, gen=gen)
            ifd = cagri_ifadesi(cag)
            try:
                v = hesapla(ifd) if ifd else None
            except Exception:  # noqa: BLE001
                v = None
            adaylar.append((ifd, v))
        def harf(ifd, v):
            if ifd is None:
                p, _ = S.harf_logit(o_ar + [u], arac=True)
                return p
            mc = [{"role": "assistant", "content": "", "tool_calls": [
                {"id": "c", "type": "function", "function": {"name": "hesap", "arguments": {"ifade": ifd}}}]},
                  {"role": "tool", "content": sonuc_metni(v) if v is not None else "Hata"}]
            p, _ = S.harf_logit(o_ar + [u] + mc, arac=True)
            return p
        g = adaylar[0]
        gecerli = [(i, v) for i, v in adaylar if v is not None]
        if gecerli:
            sayac = collections.Counter(sonuc_metni(v) for _, v in gecerli)
            en = sayac.most_common(1)[0][0]
            oy = next(a for a in gecerli if sonuc_metni(a[1]) == en)
        else:
            oy = g
        bil = next(((i, v) for i, v in gecerli if eslesen_harf(v, r["secenekler"])), g)
        say["greedy"] += int(harf(*g) == y)
        say["oz_tutarlilik"] += int(harf(*oy) == y)
        say["secenek_bilgili"] += int(harf(*bil) == y)
        n += 1
    return {a: round(b / max(1, n), 3) for a, b in say.items()} | {"n": n, "k": k, "sicaklik": sicaklik}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--sorular", required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--jifraf", action="append", default=[], help="AD=HF_DIZINI (SFT çıktısı)")
    a.add_argument("--qwen", action="append", default=[], help="AD=HF_ADI_YA_DA_DIZINI")
    a.add_argument("--azami-soru", type=int, default=0)
    a.add_argument("--cihaz", default=None)
    a.add_argument("--orneksiz", action="store_true", help="araç kolunu örneksiz (yalnız sistem şeması) ölç")
    a.add_argument("--karsi", action="store_true", help="karşı-olgusal araç testi (2612.20295)")
    a.add_argument("--dogrula", action="store_true", help="modelsiz sayı denetimi, k örnek (2612.27703)")
    x = a.parse_args()
    import torch
    cihaz = x.cihaz or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if cihaz == "cuda" else torch.float32
    sorular = [json.loads(l) for l in open(x.sorular, encoding="utf-8") if l.strip()]
    if x.azami_soru:
        sorular = sorular[: x.azami_soru]
    x.out.mkdir(parents=True, exist_ok=True)
    tum = {}
    for tur, liste in (("jifraf", x.jifraf), ("qwen", x.qwen)):
        for s in liste:
            ad, yol = s.split("=", 1)
            t0 = time.time()
            try:
                S = JifrafSar(ad, yol, cihaz, dtype) if tur == "jifraf" else QwenSar(ad, yol, cihaz, dtype)
                ozet, kayit = degerlendir(S, sorular, az_ornek=not x.orneksiz)
            except Exception:  # noqa: BLE001  bir modelin hatası diğerlerini durdurmasın
                import traceback
                traceback.print_exc()
                tum[ad] = {"hata": traceback.format_exc()[-800:]}
                continue
            try:
                if x.karsi:
                    ozet["karsi_olgusal"], _ = karsi_olgusal(S, sorular, kayit, az_ornek=not x.orneksiz)
                    print(f"[{ad} karşı-olgusal]", json.dumps(ozet["karsi_olgusal"], ensure_ascii=False), flush=True)
                if x.dogrula and tur == "jifraf":
                    ozet["dogrulama"] = dogrulama(S, sorular, az_ornek=not x.orneksiz)
                    print(f"[{ad} doğrulama]", json.dumps(ozet["dogrulama"], ensure_ascii=False), flush=True)
            except Exception:  # noqa: BLE001
                import traceback
                traceback.print_exc()
            ozet["sure_sn"] = round(time.time() - t0, 1)
            tum[ad] = ozet
            print(f"[{ad}]", json.dumps({k: v for k, v in ozet.items() if k != "alt_tur"}, ensure_ascii=False), flush=True)
            with open(x.out / f"kayit_{ad}.jsonl", "w", encoding="utf-8") as f:
                for k in kayit:
                    f.write(json.dumps(k, ensure_ascii=False) + "\n")
            json.dump(tum, open(x.out / "ozet.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            del S
            if cihaz == "cuda":
                torch.cuda.empty_cache()
    print(json.dumps(tum, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
