"""Tests for Khmer pre-TTS text normalization."""

from __future__ import annotations

from pipeline.khmer_text import integer_to_khmer, normalize_khmer_tts_text


def test_integer_to_khmer_covers_common_ranges() -> None:
    assert integer_to_khmer(0) == "សូន្យ"
    assert integer_to_khmer(15) == "ដប់ប្រាំ"
    assert integer_to_khmer(25) == "ម្ភៃប្រាំ"
    assert integer_to_khmer(105) == "មួយរយប្រាំ"
    assert integer_to_khmer(2026) == "ពីរពាន់ម្ភៃប្រាំមួយ"
    assert integer_to_khmer(1_250_000) == "មួយលានពីរសែនប្រាំម៉ឺន"


def test_normalize_khmer_tts_text_handles_currency_percent_acronyms_and_khmer_digits() -> None:
    assert (
        normalize_khmer_tts_text("ឆ្នាំ 2026 មាន AI & API តម្លៃ $50 ឬ 5000៛ កើន 25%.")
        == "ឆ្នាំ ពីរពាន់ម្ភៃប្រាំមួយ មាន អេអាយ និង អេភីអាយ តម្លៃ ហាសិបដុល្លារ ឬ ប្រាំពាន់រៀល កើន ម្ភៃប្រាំភាគរយ។"
    )
    assert normalize_khmer_tts_text("៣.៥%") == "បី ចុច ប្រាំភាគរយ"
    assert normalize_khmer_tts_text("សួស្តី   ពិភពលោក...") == "សួស្តី ពិភពលោក"


def test_normalize_khmer_tts_text_cleans_stage_cues_markdown_and_edge_numbers() -> None:
    from pipeline.khmer_text import has_speakable_text

    # Stage cues should become unpronounceable empty text rather than speaking "music"/"sighs".
    assert normalize_khmer_tts_text("[music]") == ""
    assert not has_speakable_text(normalize_khmer_tts_text("[music]"))
    assert normalize_khmer_tts_text("[laughter] សួស្តី (sighs)") == "សួស្តី"
    assert normalize_khmer_tts_text("SPEAKER_01: **សួស្តី**\u200c\u200d\ufeff!") == "សួស្តី!"

    # Negative numbers, ranges, clock times, billions, and trailing-period numbers.
    assert normalize_khmer_tts_text("សីតុណ្ហភាព -5 អង្សា") == "សីតុណ្ហភាព ដក ប្រាំ អង្សា"
    assert normalize_khmer_tts_text("មាន 50-60 នាក់") == "មាន ហាសិប ដល់ ហុកសិប នាក់"
    assert normalize_khmer_tts_text("ម៉ោង 05:00 និង 10:30") == "ម៉ោង ប្រាំ និង ដប់ សាមសិប"
    assert normalize_khmer_tts_text("1,000,000,000") == "មួយពាន់លាន"
    assert normalize_khmer_tts_text("012345678") == "សូន្យ មួយ ពីរ បី បួន ប្រាំ ប្រាំមួយ ប្រាំពីរ ប្រាំបី"
    assert normalize_khmer_tts_text("មាន 5.") == "មាន ប្រាំ។"
    # Don't mangle identifiers or ISO dates.
    assert normalize_khmer_tts_text("COVID-19") == "COVID-19"
    assert normalize_khmer_tts_text("v0.3.4") == "v0.3.4"
