"""Türkçe güvenli metin normalizasyonu.

NFKC kullanılmaz: 'ﬁ' gibi bağları çözer ama aynı zamanda tam genişlik karakterleri, üst simgeleri
ve bazı matematik sembollerini bozar. NFC + hedefli düzeltmeler uygulanır.
Büyük/küçük harf değiştirilmez (İ/ı, I/i ayrımı korunur). Gerekirse tr_lower() kullanılır.
"""
from __future__ import annotations

import re
import unicodedata

_CTRL = re.compile(r"[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f​‎‏﻿]")
_SPACES = re.compile(r"[ \t  -   　]+")
_MANY_NL = re.compile(r"\n{3,}")
_QUOTES = str.maketrans({"“": '"', "”": '"', "„": '"', "«": '"', "»": '"',
                         "‘": "'", "’": "'", "‚": "'", "′": "'"})
# Yaygın kodlama bozulmaları (UTF-8 -> Latin-1 -> UTF-8) — Türkçe karakterler
_MOJIBAKE = {"Ä±": "ı", "Ä°": "İ", "ÅŸ": "ş", "Åž": "Ş", "ÄŸ": "ğ", "Äž": "Ğ", "Ã§": "ç",
             "Ã‡": "Ç", "Ã¶": "ö", "Ã–": "Ö", "Ã¼": "ü", "Ãœ": "Ü"}
# Birleşik nokta ile yazılmış i (i + U+0307) gibi kalıntılar
_COMBINING_DOT_I = re.compile("i̇")


def fix_mojibake(text: str) -> str:
    if "Ã" not in text and "Ä" not in text and "Å" not in text:
        return text
    for bad, good in _MOJIBAKE.items():
        text = text.replace(bad, good)
    return text


def normalize(text: str, keep_code_whitespace: bool = False) -> str:
    text = fix_mojibake(text)
    text = unicodedata.normalize("NFC", text)
    text = _COMBINING_DOT_I.sub("i", text)
    text = _CTRL.sub("", text).translate(_QUOTES)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if not keep_code_whitespace:
        text = "\n".join(_SPACES.sub(" ", ln).strip() for ln in text.split("\n"))
    text = _MANY_NL.sub("\n\n", text)
    return text.strip()


_TR_UPPER = str.maketrans({"I": "ı", "İ": "i"})


def tr_lower(text: str) -> str:
    """Türkçe kurallarına uygun küçük harf (I->ı, İ->i)."""
    return text.translate(_TR_UPPER).lower()
