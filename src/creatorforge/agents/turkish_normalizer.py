"""Deterministic Turkish text normalization for TTS synthesis."""

from __future__ import annotations

import re

_ONES = ["", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz"]
_TENS = ["", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan"]

_ABBREVIATIONS = {
    r"\bvb\.": "ve benzeri",
    r"\bvs\.": "vesaire",
    r"\bdr\.": "doktor",
    r"\bprof\.": "profesör",
    r"\byy\.": "yüzyıl",
    r"\bmö\.": "milattan önce",
    r"\bms\.": "milattan sonra",
}


def turkish_lower(text: str) -> str:
    """Lowercase text respecting Turkish İ->i and I->ı rules."""
    return text.replace("İ", "i").replace("I", "ı").lower()


def int_to_turkish_words(n: int) -> str:
    """Convert an integer (0 <= n < 1_000_000) into spoken Turkish words."""
    if n < 0:
        return f"eksi {int_to_turkish_words(-n)}"
    if n == 0:
        return "sıfır"
    if n >= 1_000_000:
        millions, rem = divmod(n, 1_000_000)
        prefix = f"{int_to_turkish_words(millions)} milyon"
        return f"{prefix} {int_to_turkish_words(rem)}".strip() if rem else prefix

    parts: list[str] = []
    thousands, rem = divmod(n, 1000)
    if thousands == 1:
        parts.append("bin")
    elif thousands > 1:
        parts.append(f"{_three_digits(thousands)} bin")

    if rem > 0:
        parts.append(_three_digits(rem))
    return " ".join(parts)


def _three_digits(n: int) -> str:
    hundreds, rem = divmod(n, 100)
    tens, ones = divmod(rem, 10)
    parts: list[str] = []
    if hundreds == 1:
        parts.append("yüz")
    elif hundreds > 1:
        parts.append(f"{_ONES[hundreds]} yüz")
    if tens > 0:
        parts.append(_TENS[tens])
    if ones > 0:
        parts.append(_ONES[ones])
    return " ".join(parts)


def normalize_turkish_for_tts(text: str) -> str:
    """Normalize percentages, abbreviations, and integers for clean Turkish TTS."""
    normalized = text.strip()

    for pattern, replacement in _ABBREVIATIONS.items():
        normalized = re.sub(pattern, replacement, normalized, flags=re.IGNORECASE)

    # Percentages: %45 -> yüzde kırk beş
    normalized = re.sub(
        r"%(\d+)",
        lambda m: f"yüzde {int_to_turkish_words(int(m.group(1)))}",
        normalized,
    )

    # Standalone integers (up to 9 digits)
    normalized = re.sub(
        r"\b(\d{1,9})\b",
        lambda m: int_to_turkish_words(int(m.group(1))),
        normalized,
    )

    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized
