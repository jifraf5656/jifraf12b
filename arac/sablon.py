"""JIFRAF sohbet şablonu (SFT ve çıkarım için tek kaynak).

Biçim (boşluk ve satır sonu yok; her içerik SentencePiece ile ayrı kodlanır):

    [sep] <|system|> {sistem} <|end|> <|user|> {soru} <|end|> <|assistant|> {cevap} <|end|> <|user|> ...

- [sep]: faz 1 ön eğitimindeki belge ayracı (tok_64k'nin bos_id'si). Ön eğitimde her belge ayraçtan sonra başlıyordu,
  sohbet de öyle başlar.
- Rol işaretleri ve <|end|> tek token. tok_64k'de yoksa sozluk_genislet.py sözlüğün sonuna ekler.
- Araç çağrısı: asistan içeriği <|tool_call|>{"name": ..., "arguments": {...}}<|/tool_call|> (çağrı başına bir blok).
  Araç tanımları sistem mesajına JSON satırları olarak yazılır. Araç sonucu (ileride çok adımlı ajan için):
  rol "tool" -> <|tool_result|> {sonuç} <|end|>.
- Kayıp maskesi: yalnız asistan içeriği ve onu kapatan <|end|> (mask=1). Sistem, kullanıcı, araç sonucu ve
  <|assistant|> işaretinin kendisi kayba girmez. Üretim <|end|> görünce durur.

İçerikte bu özel dizgelerden biri geçerse örnek atılır (kullanıcı metninin rol işaretine dönüşmesini önlemek için).
"""
from __future__ import annotations

import hashlib
import json
import re

SOHBET_TOKENLARI = ["<|system|>", "<|user|>", "<|assistant|>", "<|end|>", "<|tool_call|>", "<|/tool_call|>",
                    "<|tool_result|>", "<|/tool_result|>", "<|think|>", "<|/think|>"]
ROL_TOKEN = {"system": "<|system|>", "user": "<|user|>", "assistant": "<|assistant|>", "tool": "<|tool_result|>"}

# Duet verisindeki (jifraf-duet/*.jsonl) sistem istemiyle aynı.
VARSAYILAN_SISTEM = ("Sen JIFRAF'sın: Patron'un yapay zekâsı. Türkçe, doğru ve özlü konuşursun; bilmediğini uydurmazsın, "
                     "gerektiğinde itiraz edersin. Yalnızca Türkçe yaz.")
ARAC_BASLIK = "Kullanabileceğin araçlar (her satır bir aracın JSON şeması):"
ARAC_TALIMAT = ("Bir aracı çağırman gerekirse cevabın yalnızca araç çağrısı bloklarından oluşsun; her blokta "
                '{"name": araç_adı, "arguments": {...}} biçiminde geçerli JSON yaz. Araç gerekmiyorsa normal cevap ver.')

_OZEL_DESEN = re.compile(r"<\|/?[a-z_0-9:]+\|>")


class SablonHatasi(ValueError):
    pass


class Sablon:
    """sp: tok_64k'nin ÖZGÜN SentencePiece işlemcisi (içerik bununla kodlanır; özel dizgeler içerikte özel token olmaz).
    ozel: {"<|user|>": id, ...} (sozluk_genislet.py çıktısı), sep: belge ayracı."""

    def __init__(self, sp, ozel: dict, sep: int):
        self.sp, self.ozel, self.sep = sp, dict(ozel), int(sep)
        eksik = [t for t in SOHBET_TOKENLARI if t not in self.ozel]
        if eksik:
            raise SablonHatasi(f"özel token kimliği eksik: {eksik}")
        self.end = self.ozel["<|end|>"]
        self.ozel_kume = set(self.ozel.values())

    # ------------------------------------------------------------------ kodlama
    def icerik(self, metin: str) -> list[int]:
        if _OZEL_DESEN.search(metin) and any(t in metin for t in self.ozel):
            raise SablonHatasi("içerikte özel token dizgesi var")
        return list(self.sp.encode(metin))

    @staticmethod
    def arac_cagrilari(m: dict) -> list[dict]:
        out = []
        for c in m.get("tool_calls") or []:
            f = c.get("function", c)
            arg = f.get("arguments", {})
            if isinstance(arg, str):
                arg = json.loads(arg)
            out.append({"name": f["name"], "arguments": arg})
        return out

    @staticmethod
    def arac_sistemi(sistem: str | None, tools: list) -> str:
        satirlar = [json.dumps(t.get("function", t), ensure_ascii=False, separators=(", ", ": ")) for t in tools]
        bas = (sistem.strip() + "\n\n") if sistem else ""
        return bas + ARAC_BASLIK + "\n" + "\n".join(satirlar) + "\n\n" + ARAC_TALIMAT

    def mesajlar_hazirla(self, ornek: dict, sistem_ekle: bool, sistem_metni: str = VARSAYILAN_SISTEM) -> list[dict]:
        """Veri satırını (messages [+ tools]) şablona girecek mesaj listesine çevirir."""
        msj = [dict(m) for m in ornek["messages"]]
        tools = ornek.get("tools") or []
        sistem = None
        if msj and msj[0]["role"] == "system":
            sistem = msj.pop(0)["content"]
        elif sistem_ekle or tools:
            sistem = sistem_metni
        if tools:
            sistem = self.arac_sistemi(sistem, tools)
        return ([{"role": "system", "content": sistem}] if sistem else []) + msj

    def asistan_icerik(self, m: dict) -> list[int]:
        ids = []
        if m.get("content"):
            ids += self.icerik(m["content"])
        for c in self.arac_cagrilari(m):
            ids += [self.ozel["<|tool_call|>"]] + self.icerik(json.dumps(c, ensure_ascii=False)) + [self.ozel["<|/tool_call|>"]]
        if not ids:
            raise SablonHatasi("boş asistan mesajı")
        return ids

    def kodla(self, mesajlar: list[dict], azami: int | None = None, tum_asistan: bool = True) -> tuple[list[int], list[int]]:
        """Eğitim örneği: (ids, mask). mask[i]=1 -> ids[i] tahmin hedefi (kayba girer).
        azami verilirse sığmayan son turlar atılır (tur sınırında); hiçbir asistan turu sığmazsa SablonHatasi."""
        ids, mask = [self.sep], [0]
        son_gecerli = None  # (uzunluk, asistan_sayisi)
        n_asistan = 0
        son_asistan_idx = max((i for i, m in enumerate(mesajlar) if m["role"] == "assistant"), default=-1)
        if son_asistan_idx < 0:
            raise SablonHatasi("asistan mesajı yok")
        for i, m in enumerate(mesajlar):
            rol = m["role"]
            if rol not in ROL_TOKEN:
                raise SablonHatasi(f"bilinmeyen rol {rol}")
            if rol == "assistant":
                govde = self.asistan_icerik(m) + [self.end]
                ogren = 1 if (tum_asistan or i == son_asistan_idx) else 0
                if mesaj_egitilmez(m):
                    ogren = 0
                ids += [self.ozel["<|assistant|>"]] + govde
                mask += [0] + [ogren] * len(govde)
                n_asistan += 1
                if azami is None or len(ids) <= azami:
                    son_gecerli = (len(ids), n_asistan)
                else:
                    break
            else:
                govde = self.icerik(m.get("content") or "") + [self.end]
                ids += [self.ozel[ROL_TOKEN[rol]]] + govde
                mask += [0] * (1 + len(govde))
                if azami is not None and len(ids) > azami:
                    break
        if son_gecerli is None:
            raise SablonHatasi("ilk asistan turu azami uzunluğa sığmıyor")
        n = son_gecerli[0]
        if not any(mask[:n]):
            raise SablonHatasi("kayba giren asistan turu yok")
        return ids[:n], mask[:n]

    def istem(self, mesajlar: list[dict]) -> list[int]:
        """Çıkarım istemi: geçmiş + açık <|assistant|> (son mesaj kullanıcı ya da araç sonucu olmalı)."""
        ids = [self.sep]
        for m in mesajlar:
            if m["role"] == "assistant":
                ids += [self.ozel["<|assistant|>"]] + self.asistan_icerik(m) + [self.end]
            else:
                ids += [self.ozel[ROL_TOKEN[m["role"]]]] + self.icerik(m.get("content") or "") + [self.end]
        return ids + [self.ozel["<|assistant|>"]]

    # ------------------------------------------------------------------ çözme
    def coz(self, ids: list[int]) -> dict:
        """Üretilen asistan token'ları -> {"content", "tool_calls", "bitti"} (<|end|>'de keser)."""
        bitti = self.end in ids
        if bitti:
            ids = ids[: ids.index(self.end)]
        tc_ac, tc_kap = self.ozel["<|tool_call|>"], self.ozel["<|/tool_call|>"]
        metin, cagrilar, parca, icinde = [], [], [], False
        for t in ids:
            if t == tc_ac:
                icinde, parca = True, []
            elif t == tc_kap and icinde:
                icinde = False
                s = self.sp.decode(parca).strip()
                try:
                    cagrilar.append(json.loads(s))
                except json.JSONDecodeError:
                    cagrilar.append({"_bozuk": s})
            elif icinde:
                parca.append(t)
            elif t not in self.ozel_kume:
                metin.append(t)
        if icinde:
            cagrilar.append({"_bozuk": self.sp.decode(parca).strip(), "_kapanmadi": True})
        return {"content": self.sp.decode(metin).strip(), "tool_calls": cagrilar, "bitti": bitti}

    def gorunur(self, ids: list[int], mask: list[int] | None = None) -> str:
        """Hata ayıklama: tokenları metne çevirir; kayba girenler [[...]] içinde."""
        ters = {v: k for k, v in self.ozel.items()}
        out, parca, pm = [], [], None

        def bosalt():
            if parca:
                s = self.sp.decode(parca)
                out.append(f"[[{s}]]" if pm else s)

        for i, t in enumerate(ids):
            m = mask[i] if mask is not None else 0
            if t in ters or t == self.sep:
                bosalt(); parca = []
                tok = ters.get(t, "[sep]")
                out.append(f"[[{tok}]]" if m else tok)
                pm = None
            else:
                if pm is not None and m != pm:
                    bosalt(); parca = []
                parca.append(t); pm = m
        bosalt()
        return "".join(out)


def mesaj_egitilmez(m: dict) -> bool:
    """Veride bir asistan turu bilerek kayıptan çıkarılabilir: {"weight": 0} (yaygın SFT biçimi)
    ya da {"egit": false}. Örn. sonradan düzeltilen yanlış ilk cevap."""
    w = m.get("weight", m.get("loss_weight"))
    if w is not None and float(w) == 0.0:
        return True
    return m.get("egit") is False


def kararli_oran(anahtar: str, tohum: int = 0) -> float:
    """Kimliğe bağlı, çalıştırmadan bağımsız [0,1) sayı (sistem istemi ekleme, doğrulama ayrımı)."""
    h = hashlib.sha1(f"{tohum}:{anahtar}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2 ** 64


def ozel_yukle(yol) -> dict:
    """sozluk_genislet.py'nin yazdığı ozel_tokenlar.json -> {"ozel": {...}, "sep": int, "vocab": int, "maske": int}."""
    with open(yol, encoding="utf-8") as f:
        return json.load(f)


def sablon_kur(tok_yolu, ozel_yolu):
    import sentencepiece as spm
    oz = ozel_yukle(ozel_yolu)
    sp = spm.SentencePieceProcessor(model_file=str(tok_yolu))
    return Sablon(sp, oz["ozel"], oz["sep"]), oz
