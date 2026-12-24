"""Kalite filtreleri (Gopher / FineWeb kurallarından uyarlanmış, Türkçe eşiklerle) ve kişisel veri maskeleme.

filter_reasons(text, lang) boş liste döndürürse belge geçer; aksi halde ret gerekçeleri listelenir.
Eşikler ilk değerlerdir; Faz 1'de örneklem üzerinde insan incelemesiyle ayarlanacaktır.
"""
from __future__ import annotations

import re
from collections import Counter

_WORD = re.compile(r"\w+", re.UNICODE)


def filter_reasons(text: str, lang: str) -> list[str]:
    reasons = []
    words = _WORD.findall(text)
    n = len(words)
    if lang == "code":
        lines = text.split("\n")
        if len(text) < 100:
            reasons.append("kod_cok_kisa")
        if max((len(l) for l in lines), default=0) > 1000:
            reasons.append("kod_asiri_uzun_satir")          # minify edilmiş / üretilmiş dosya
        if sum(c.isalnum() for c in text) / max(1, len(text)) < 0.25:
            reasons.append("kod_alfanumerik_az")
        return reasons
    if n < 50:
        reasons.append("cok_kisa")
    if n > 200_000:
        reasons.append("cok_uzun")
    if n:
        mean_len = sum(len(w) for w in words) / n
        lo, hi = (3, 12) if lang == "tr" else (3, 10)           # Türkçe kelimeler eklerle uzar
        if not lo <= mean_len <= hi:
            reasons.append("ortalama_kelime_boyu")
    letters = sum(c.isalpha() for c in text)
    if letters / max(1, len(text)) < 0.6:
        reasons.append("harf_orani_dusuk")
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    if lines:
        dup = sum(c - 1 for c in Counter(lines).values() if c > 1) / len(lines)
        if dup > 0.3:
            reasons.append("tekrarli_satir")
        bullets = sum(l.startswith(("•", "-", "*", "·")) for l in lines) / len(lines)
        if bullets > 0.9:
            reasons.append("madde_isareti_yogun")
        short = sum(len(l) < 30 for l in lines) / len(lines)
        if short > 0.67 and len(lines) > 5:
            reasons.append("kisa_satir_yogun")                  # menü, gezinme, liste sayfaları
        no_punct = sum(not l.endswith((".", "!", "?", ":", '"', ")")) for l in lines) / len(lines)
        if no_punct > 0.9 and len(lines) > 5:
            reasons.append("noktalama_yok")
    if n >= 20:
        grams = Counter(tuple(words[i:i + 3]) for i in range(n - 2))
        top = grams.most_common(1)[0][1] * 3 / n if grams else 0
        if top > 0.2:
            reasons.append("tekrarli_3gram")
    lowered = text.lower()
    for bad in ("lorem ipsum", "javascript'i etkinleştir", "enable javascript", "çerez politikası"):
        if bad in lowered:
            reasons.append("sablon_metin")
            break
    return reasons


# ---------------------------------------------------------------- kişisel veri
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_PHONE_TR = re.compile(r"(?<!\d)(?:\+?90[\s-]?)?0?\(?5\d{2}\)?[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}(?!\d)")
_IBAN_TR = re.compile(r"\bTR\d{2}(?:\s?\d{4}){5}\s?\d{2}\b", re.I)
_TCKN = re.compile(r"(?<!\d)[1-9]\d{10}(?!\d)")
_IPV4 = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")


def is_valid_tckn(s: str) -> bool:
    """T.C. kimlik numarası sağlama algoritması (rastgele 11 haneli sayıları maskelememek için)."""
    if len(s) != 11 or not s.isdigit() or s[0] == "0":
        return False
    d = [int(c) for c in s]
    d10 = ((sum(d[0:9:2]) * 7) - sum(d[1:8:2])) % 10
    d11 = sum(d[:10]) % 10
    return d[9] == d10 and d[10] == d11


def mask_pii(text: str) -> tuple[str, Counter]:
    counts: Counter = Counter()

    def sub(pattern, tag, check=None):
        nonlocal text

        def repl(m):
            if check and not check(m.group(0)):
                return m.group(0)
            counts[tag] += 1
            return f"<{tag}>"
        text = pattern.sub(repl, text)

    sub(_EMAIL, "EPOSTA")
    sub(_IBAN_TR, "IBAN")
    sub(_TCKN, "TCKN", is_valid_tckn)
    sub(_PHONE_TR, "TELEFON")
    sub(_IPV4, "IP")
    return text, counts
