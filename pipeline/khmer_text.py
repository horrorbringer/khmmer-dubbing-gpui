"""Khmer pre-TTS text normalization for natural pronunciation and pauses."""

from __future__ import annotations

import re

_KHMER_DIGIT_TRANS = str.maketrans("០១២៣៤៥៦៧៨៩", "0123456789")

_DIGITS: dict[int, str] = {
    0: "សូន្យ",
    1: "មួយ",
    2: "ពីរ",
    3: "បី",
    4: "បួន",
    5: "ប្រាំ",
    6: "ប្រាំមួយ",
    7: "ប្រាំពីរ",
    8: "ប្រាំបី",
    9: "ប្រាំបួន",
}

_TENS: dict[int, str] = {
    1: "ដប់",
    2: "ម្ភៃ",
    3: "សាមសិប",
    4: "សែសិប",
    5: "ហាសិប",
    6: "ហុកសិប",
    7: "ចិតសិប",
    8: "ប៉ែតសិប",
    9: "កៅសិប",
}

_ACRONYMS: dict[str, str] = {
    "AI": "អេអាយ",
    "API": "អេភីអាយ",
    "CPU": "ស៊ីភីយូ",
    "GPU": "ជីភីយូ",
    "HD": "អេចឌី",
    "IT": "អាយធី",
    "OK": "អូខេ",
    "PDF": "ភីឌីអេហ្វ",
    "TV": "ធីវី",
    "URL": "យូអារអែល",
    "USB": "យូអេសប៊ី",
    "VIP": "វីអាយភី",
}


def integer_to_khmer(value: int) -> str:
    """Convert a non-negative integer into natural spoken Khmer words."""
    if value < 0:
        return f"ដក {integer_to_khmer(-value)}"
    if value < 10:
        return _DIGITS[value]
    if value < 100:
        ten, rem = divmod(value, 10)
        return f"{_TENS[ten]}{_DIGITS[rem] if rem else ''}"

    for divisor, unit in (
        (1_000_000, "លាន"),
        (100_000, "សែន"),
        (10_000, "ម៉ឺន"),
        (1_000, "ពាន់"),
        (100, "រយ"),
    ):
        if value >= divisor:
            quot, rem = divmod(value, divisor)
            prefix = integer_to_khmer(quot) if divisor >= 1_000_000 else _DIGITS[quot]
            return f"{prefix}{unit}{integer_to_khmer(rem) if rem else ''}"
    return str(value)


def numeric_token_to_khmer(raw_num: str) -> str:
    """Convert an integer or decimal numeric string (ASCII/Khmer digits) to Khmer words."""
    cleaned = raw_num.translate(_KHMER_DIGIT_TRANS).replace(",", "").strip()
    if not cleaned:
        return raw_num

    sign = ""
    if cleaned.startswith("-"):
        sign = "ដក "
        cleaned = cleaned[1:]

    if "." in cleaned:
        int_part, frac_part = cleaned.split(".", 1)
        int_words = integer_to_khmer(int(int_part)) if int_part else _DIGITS[0]
        frac_words = " ".join(_DIGITS[int(ch)] for ch in frac_part if ch.isdigit())
        return f"{sign}{int_words} ចុច {frac_words}".strip()

    if not cleaned.isdigit():
        return raw_num
    num = int(cleaned)
    if num > 999_999_999:
        return sign + " ".join(_DIGITS[int(ch)] for ch in cleaned)
    return f"{sign}{integer_to_khmer(num)}"


_ACRONYM_RE = re.compile(
    r"(?<![A-Za-z0-9])(" + "|".join(sorted(_ACRONYMS, key=len, reverse=True)) + r")(?![A-Za-z0-9])"
)
_NUM_PATTERN = r"(?:[0-9០-៩]{1,3}(?:,[0-9០-៩]{3})+|[0-9០-៩]+)(?:\.[0-9០-៩]+)?"
_DOLLAR_RE = re.compile(rf"\$\s*({_NUM_PATTERN})|({_NUM_PATTERN})\s*\$")
_RIEL_RE = re.compile(rf"({_NUM_PATTERN})\s*៛")
_PERCENT_RE = re.compile(rf"({_NUM_PATTERN})\s*%")
_NUMBER_RE = re.compile(rf"(?<![A-Za-z0-9_.\-/])({_NUM_PATTERN})(?![A-Za-z0-9_.\-/])")


def has_speakable_text(text: str) -> bool:
    """Return True if text contains at least one speakable letter, digit, or Khmer syllable."""
    return bool(re.search(r"[0-9A-Za-z\u1780-\u17D3]", text or ""))


def normalize_khmer_tts_text(text: str) -> str:
    """Normalize Khmer text before TTS so numbers, acronyms, and pauses sound natural."""
    out = str(text or "").strip()
    if not out:
        return ""

    # Strip emoji / non-BMP decorative glyphs that cause Edge TTS NoAudioReceived.
    out = re.sub(r"[\U00010000-\U0010ffff\u2600-\u27BF]+", " ", out)
    # Strip CJK/subtitle brackets & decorative quotes that introduce unnatural TTS pauses.
    out = re.sub(r"[【】「」『』《》〈〉«»“”\"\[\]]+", " ", out)
    out = re.sub(r"\s*&\s*", " និង ", out)
    out = _DOLLAR_RE.sub(
        lambda m: f" {numeric_token_to_khmer(m.group(1) or m.group(2))}ដុល្លារ ",
        out,
    )
    out = _RIEL_RE.sub(
        lambda m: f" {numeric_token_to_khmer(m.group(1))}រៀល ",
        out,
    )
    out = _PERCENT_RE.sub(
        lambda m: f" {numeric_token_to_khmer(m.group(1))}ភាគរយ ",
        out,
    )
    out = _NUMBER_RE.sub(
        lambda m: f" {numeric_token_to_khmer(m.group(1))} ",
        out,
    )
    out = _ACRONYM_RE.sub(lambda m: f" {_ACRONYMS[m.group(1)]} ", out)

    out = re.sub(r"\.\.\.|…", " ", out)
    out = re.sub(r"([!?។]){2,}", r"\1", out)
    out = re.sub(r"(?<!\S)\.(?!\S)|(?<=\S)\.(?=\s|$)", "។", out)
    out = re.sub(r"\s+([។!?])", r"\1", out)
    out = re.sub(r"\s+", " ", out).strip()
    return out
