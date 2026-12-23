"""Tests for Khmer and dual-language subtitle export (pipeline.subtitles)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pipeline import subtitles


def test_format_timestamp_srt_and_vtt() -> None:
    assert subtitles.format_timestamp(0.0, "srt") == "00:00:00,000"
    assert subtitles.format_timestamp(65.432, "srt") == "00:01:05,432"
    assert subtitles.format_timestamp(3661.9999, "vtt") == "01:01:02.000"


def test_build_subtitle_text_srt_and_dual_vtt() -> None:
    segments = [
        {
            "start": 0.0,
            "end": 2.5,
            "source_text": "Hello.",
            "km_text": "សួស្តី។",
        },
        {
            "start": 2.5,
            "end": 3.0,
            "source_text": "",
            "km_text": "   ",
        },
        {
            "start": 3.2,
            "end": 5.0,
            "source_text": "Welcome.",
            "km_text": "សូមស្វាគមន៍។",
        },
    ]

    srt = subtitles.build_subtitle_text(segments, fmt="srt", dual=False)
    assert srt == (
        "1\n00:00:00,000 --> 00:00:02,500\nសួស្តី។\n\n"
        "2\n00:00:03,200 --> 00:00:05,000\nសូមស្វាគមន៍។\n"
    )

    vtt_dual = subtitles.build_subtitle_text(segments, fmt="vtt", dual=True)
    assert vtt_dual.startswith("WEBVTT\n\n")
    assert "00:00:00.000 --> 00:00:02.500\nសួស្តី។\nHello." in vtt_dual
    assert "00:00:03.200 --> 00:00:05.000\nសូមស្វាគមន៍។\nWelcome." in vtt_dual

    # M1-only transcript (empty km_text, populated source_text) exports source cues cleanly.
    untranslated = [
        {"start": 0.0, "end": 1.8, "source_text": "你好世界", "km_text": ""},
        {"start": 2.0, "end": 3.5, "source_text": "怎么回事", "km_text": ""},
    ]
    src_srt = subtitles.build_subtitle_text(untranslated, fmt="srt", dual=False)
    assert "1\n00:00:00,000 --> 00:00:01,800\n你好世界\n\n" in src_srt
    assert "2\n00:00:02,000 --> 00:00:03,500\n怎么回事\n" in src_srt


def test_subtitles_cli_writes_file_and_validates_format(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    src = tmp_path / "translated_km.json"
    out_srt = tmp_path / "out.srt"
    src.write_text(
        json.dumps(
            {
                "segments": [
                    {
                        "start": 0.0,
                        "end": 2.0,
                        "source_text": "Test.",
                        "km_text": "សាកល្បង។",
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    assert subtitles.main([str(src), "-o", str(out_srt), "--dual"]) == 0
    content = out_srt.read_text(encoding="utf-8")
    assert "សាកល្បង។\nTest." in content
    assert "Wrote SRT subtitles" in capsys.readouterr().out


def test_parse_srt_vtt_and_ass_files(tmp_path: Path) -> None:
    from pipeline import import_sub, merge

    srt = tmp_path / "sample.srt"
    srt.write_text(
        "1\n00:00:01,250 --> 00:00:03,500\n<i>[SPEAKER_01]: Hello there!</i>\nSecond line\n\n"
        "2\n00:00:04,000 --> 00:00:06,100\nGeneral Kenobi.\n",
        encoding="utf-8",
    )
    srt_cues = subtitles.parse_subtitle_file(srt)
    assert len(srt_cues) == 2
    assert srt_cues[0] == {
        "start": 1.25,
        "end": 3.5,
        "speaker": "SPEAKER_01",
        "text": "Hello there! Second line",
    }

    vtt = tmp_path / "sample.vtt"
    vtt.write_text(
        "WEBVTT\n\nNOTE ignore comment\n\n00:05.500 --> 00:07.000\nWebVTT line.\n",
        encoding="utf-8",
    )
    vtt_cues = subtitles.parse_subtitle_file(vtt)
    assert vtt_cues == [
        {"start": 5.5, "end": 7.0, "speaker": "SPEAKER_00", "text": "WebVTT line."}
    ]

    ass = tmp_path / "sample.ass"
    ass.write_text(
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        "Dialogue: 0,0:00:02.10,0:00:04.05,Default,Hero,0,0,0,,{\\an8}First\\Nline!\n",
        encoding="utf-8",
    )
    ass_cues = subtitles.parse_subtitle_file(ass)
    assert ass_cues == [
        {"start": 2.1, "end": 4.05, "speaker": "Hero", "text": "First line!"}
    ]

    # Auto-detect Khmer subtitles skips M2 translation completely.
    km_srt = tmp_path / "khmer.srt"
    km_srt.write_text(
        "1\n00:00:00,000 --> 00:00:02,000\nសួស្តីពិភពលោក\n",
        encoding="utf-8",
    )
    km_out = tmp_path / "km_translated.json"
    res = import_sub.import_subtitle_to_json(km_srt, km_out)
    assert res["mode"] == "khmer"
    assert res["backend"] == "imported_khmer_subtitle"
    assert res["segments"][0]["km_text"] == "សួស្តីពិភពលោក"

    # Burn style includes opaque mask box and top alignment flags cleanly.
    cmd = merge.build_merge_cmd(
        video_path=Path("in.mp4"),
        dubbed_audio_path=Path("dub.wav"),
        output_video_path=Path("out.mp4"),
        subtitle_path=Path("km.srt"),
        burn_subtitles=True,
        subtitle_box=True,
        subtitle_position="top",
    )
    vf_arg = cmd[cmd.index("-vf") + 1]
    assert "BorderStyle=3" in vf_arg
    assert "Alignment=6" in vf_arg


def test_build_ass_capcut_and_karaoke_styles(tmp_path: Path) -> None:
    from pipeline import merge

    segments = [
        {
            "start": 0.5,
            "end": 2.5,
            "speaker": "SPEAKER_00",
            "source_text": "Hello everyone!",
            "km_text": "សួស្តីអ្នកទាំងអស់គ្នាថ្ងៃនេះសប្បាយណាស់",
        }
    ]
    capcut_ass = subtitles.build_ass_subtitle_text(
        segments, style="capcut", dual=True, position="bottom"
    )
    assert "[V4+ Styles]" in capcut_ass
    assert "Kantumruy Pro" in capcut_ass
    assert "&H004CE0FF" in capcut_ass
    assert r"\fscx88\fscy88\t(0,110,\fscx106\fscy106)" in capcut_ass
    assert r"{\kf" in capcut_ass
    assert r"\N{\rSubSource}Hello everyone!" in capcut_ass

    karaoke_ass = subtitles.build_ass_subtitle_text(
        segments, style="karaoke", dual=False, position="top"
    )
    assert "&H0047E3FF" in karaoke_ass
    assert ",3,3,0,8," in karaoke_ass  # BorderStyle=3, Alignment=8 (top)

    # CLI exports .ass cleanly and merge.build_merge_cmd skips force_style for .ass
    src = tmp_path / "translated_km.json"
    out_ass = tmp_path / "out.ass"
    src.write_text(json.dumps({"segments": segments}, ensure_ascii=False), encoding="utf-8")
    assert subtitles.main([str(src), "-o", str(out_ass), "--format", "ass", "--style", "capcut"]) == 0
    assert out_ass.is_file()
    assert r"{\kf" in out_ass.read_text(encoding="utf-8")

    ass_cmd = merge.build_merge_cmd(
        video_path=Path("in.mp4"),
        dubbed_audio_path=Path("dub.wav"),
        output_video_path=Path("out.mp4"),
        subtitle_path=out_ass,
        burn_subtitles=True,
    )
    ass_vf = ass_cmd[ass_cmd.index("-vf") + 1]
    assert "out.ass" in ass_vf
    assert "force_style" not in ass_vf
