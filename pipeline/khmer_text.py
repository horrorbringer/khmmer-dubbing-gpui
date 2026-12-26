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
    # Preserve digit-by-digit reading for phone-number-like codes (leading zero, 7+ digits)
    # and values >= 1 trillion; read up to 999 billion naturally in Khmer (e.g. 1B -> មួយពាន់លាន).
    if (len(cleaned) >= 7 and cleaned.startswith("0")) or len(cleaned) > 12:
        return sign + " ".join(_DIGITS[int(ch)] for ch in cleaned)
    num = int(cleaned)
    return f"{sign}{integer_to_khmer(num)}"


_ACRONYM_RE = re.compile(
    r"(?<![A-Za-z0-9])(" + "|".join(sorted(_ACRONYMS, key=len, reverse=True)) + r")(?![A-Za-z0-9])"
)
_ZERO_WIDTH_RE = re.compile(r"[\ufeff\u200c\u200d\u2060\u00ad]+")
_SPEAKER_TAG_PREFIX_RE = re.compile(
    r"^\s*(?:\[\s*SPEAKER_\d+\s*\]|SPEAKER_\d+)\s*[:：\-]\s*",
    re.IGNORECASE,
)
_STAGE_CUE_WORDS = (
    r"music|bgm|song|singing|applause|clapping|laughter|laughs?|laughing|"
    r"chuckles?|chuckling|giggles?|giggling|sighs?|sighing|gasps?|gasping|"
    r"groans?|groaning|moans?|moaning|crying|sobbing|weeping|screaming|"
    r"shouting|cheering|cheers|coughs?|coughing|sneezes?|sneezing|panting|"
    r"breathing|snoring|whistling|whispering|silence|inaudible|unintelligible|"
    r"crosstalk|indistinct|sfx|sound\s+effects?|footsteps|beep(?:ing|s)?|"
    r"buzzing|static|thunder|rain|wind|siren|alarm|"
    r"(?:background|upbeat|dramatic|soft|sad|happy|suspenseful)\s+(?:music|noise|chatter|voices?)|"
    r"(?:door|phone|bell|gunshot|explosion|car|engine)\s+[A-Za-z]+|"
    r"speaker[\s_]*\d+"
)
_STAGE_CUE_RE = re.compile(
    rf"[\[\(]\s*(?:{_STAGE_CUE_WORDS})\s*[\]\)]",
    re.IGNORECASE,
)
_MARKDOWN_BOLD_RE = re.compile(r"(\*\*|__)(.+?)\1")
_MARKDOWN_INLINE_RE = re.compile(r"(?<!\w)([*`])([^\s*`][^*`]*?)\1(?!\w)")
_NUM_PATTERN = r"(?:[0-9០-៩]{1,3}(?:,[0-9០-៩]{3})+|[0-9០-៩]+)(?:\.[0-9០-៩]+)?"
_DOLLAR_RE = re.compile(rf"\$\s*({_NUM_PATTERN})|({_NUM_PATTERN})\s*\$")
_RIEL_RE = re.compile(rf"({_NUM_PATTERN})\s*៛")
_PERCENT_RE = re.compile(rf"({_NUM_PATTERN})\s*%")
_TIME_RE = re.compile(
    r"(?<![A-Za-z0-9_.\-/:])([0-9០-៩]{1,2}):([0-9០-៩]{2})(?![A-Za-z0-9_.\-/:])"
)
_RANGE_RE = re.compile(
    rf"(?<![A-Za-z0-9_.\-/])({_NUM_PATTERN})\s*[-–—]\s*({_NUM_PATTERN})(?![A-Za-z0-9_\-/]|\.[0-9០-៩])"
)
_NEG_NUMBER_RE = re.compile(
    rf"(?:^|(?<=[\s(\u1780-\u17FF]))-({_NUM_PATTERN})(?![A-Za-z0-9_\-/]|\.[0-9០-៩])"
)
_NUMBER_RE = re.compile(
    rf"(?<![A-Za-z0-9_.\-/])({_NUM_PATTERN})(?![A-Za-z0-9_\-/]|\.[0-9០-៩])"
)


def _time_token_to_khmer(match: re.Match[str]) -> str:
    """Convert clock-style HH:MM tokens into natural spoken Khmer."""
    hh_str = match.group(1).translate(_KHMER_DIGIT_TRANS)
    mm_str = match.group(2).translate(_KHMER_DIGIT_TRANS)
    hh = int(hh_str)
    mm = int(mm_str)
    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        return match.group(0)
    if mm == 0:
        return f" {integer_to_khmer(hh)} "
    return f" {integer_to_khmer(hh)} {integer_to_khmer(mm)} "


def has_speakable_text(text: str) -> bool:
    """Return True if text contains at least one speakable letter, digit, or Khmer syllable."""
    return bool(re.search(r"[0-9A-Za-z\u1780-\u17D3]", text or ""))


def normalize_khmer_tts_text(text: str) -> str:
    """Normalize Khmer text before TTS so numbers, acronyms, and pauses sound natural."""
    out = str(text or "").strip()
    if not out:
        return ""

    # Strip invisible zero-width joiners / BOM / soft hyphens that confuse TTS shaping.
    out = _ZERO_WIDTH_RE.sub("", out)
    out = re.sub(r"\u200b+", "\u200b", out)
    # Strip accidental speaker tags (e.g. "SPEAKER_00: ...") and non-spoken subtitle cues.
    out = _SPEAKER_TAG_PREFIX_RE.sub("", out)
    out = _STAGE_CUE_RE.sub(" ", out)
    # Unwrap markdown emphasis markers (**bold**, *italic*, `code`) pasted from browser LLMs.
    out = _MARKDOWN_BOLD_RE.sub(r"\2", out)
    out = _MARKDOWN_INLINE_RE.sub(r"\2", out)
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
    out = _TIME_RE.sub(_time_token_to_khmer, out)
    out = _RANGE_RE.sub(
        lambda m: f" {numeric_token_to_khmer(m.group(1))} ដល់ {numeric_token_to_khmer(m.group(2))} ",
        out,
    )
    out = _NEG_NUMBER_RE.sub(
        lambda m: f" {numeric_token_to_khmer('-' + m.group(1))} ",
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
