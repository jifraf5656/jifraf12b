"""Sürekli kalite puanı (0..1): FineWeb-Edu tarzı sınıflandırıcının yerini tutan kural tabanlı ilk sürüm.

quality.filter_reasons geç/kal süzgecidir; bu modül geçen belgeleri SIRALAR. Amaç iki kullanım:
  1) alt dilimi atmak (ör. en düşük %30),
  2) eğitimin sonunda yalnız yüksek puanlı veriyle soğutma (train.py --cooldown-data).

Puan, açıklayıcı/öğretici düzyazıyı ödüllendirir; tık tuzağı, liste, kırpık ve tekrarlı metni cezalandırır.
Bu bir sezgisel yaklaşımdır: LLM etiketli örneklem gelince aynı arayüzle (score) küçük bir sınıflandırıcıyla değiştirilecek.
"""
from __future__ import annotations

import re

_WORD = re.compile(r"\w+", re.UNICODE)
_SENT = re.compile(r"[.!?]+(?:\s+|$)")
_CONN_TR = ("çünkü", "bu nedenle", "bu yüzden", "örneğin", "ancak", "dolayısıyla", "böylece", "yani", "ayrıca",
            "buna karşın", "sonuç olarak", "olarak tanımlanır", "anlamına gelir", "sayesinde", "nedeniyle")
_CONN_EN = ("because", "therefore", "for example", "however", "thus", "which means", "in other words",
            "as a result", "is defined as", "moreover", "although", "consequently")
_BAIT = ("tıklayın", "tıkla", "şok", "işte o", "inanamayacaksınız", "bomba", "flaş", "click here", "subscribe",
         "abone ol", "paylaş", "takip et", "galeri", "foto galeri", "video için")


def _band(x: float, lo: float, hi: float, soft: float) -> float:
    """[lo, hi] içinde 1; dışında soft uzaklıkta 0'a doğrusal iner."""
    if lo <= x <= hi:
        return 1.0
    d = (lo - x) if x < lo else (x - hi)
    return max(0.0, 1.0 - d / soft)


def features(text: str, lang: str = "tr") -> dict[str, float]:
    words = _WORD.findall(text)
    n = max(1, len(words))
    sents = [s for s in _SENT.split(text) if s.strip()]
    low = text.lower()
    head = [w.lower() for w in words[:300]]
    conn = _CONN_TR if lang == "tr" else _CONN_EN
    n_conn = sum(low.count(c) for c in conn)
    n_bait = sum(low.count(b) for b in _BAIT)
    chars = max(1, len(text))
    return {
        "sent_len": _band(n / max(1, len(sents)), 8, 32, 20),                 # cümle başına kelime
        "diversity": _band(len(set(head)) / max(1, len(head)), 0.45, 0.85, 0.3),
        "length": _band(n, 80, 5000, 80),
        "connectives": min(1.0, n_conn / (n / 100) / 1.5),                    # 100 kelimede 1,5 bağlaç = tam puan
        "punct_ok": _band(sum(text.count(c) for c in ",;:") / n, 0.03, 0.2, 0.1),
        "no_bait": max(0.0, 1.0 - n_bait / (n / 150)),
        "no_shout": max(0.0, 1.0 - 8 * (text.count("!") + text.count("?") * 0.3 + text.count("...")) / n),
        "caps_ok": max(0.0, 1.0 - 5 * max(0.0, sum(c.isupper() for c in text) / chars - 0.06)),
        "digits_ok": max(0.0, 1.0 - 4 * max(0.0, sum(c.isdigit() for c in text) / chars - 0.05)),
    }


_W = {"sent_len": 0.18, "diversity": 0.14, "length": 0.10, "connectives": 0.20, "punct_ok": 0.10,
      "no_bait": 0.10, "no_shout": 0.08, "caps_ok": 0.05, "digits_ok": 0.05}


def score(text: str, lang: str = "tr") -> float:
    f = features(text, lang)
    return sum(_W[k] * f[k] for k in _W)
