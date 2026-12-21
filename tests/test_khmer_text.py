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
