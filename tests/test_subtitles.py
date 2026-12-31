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


def test_full_subtitle_config_colors_pos_chunks_soft_cc_and_quick_burn(tmp_path: Path) -> None:
    import shutil
    import subprocess
    from pipeline import merge

    segments = [
        {
            "start": 0.1,
            "end": 1.4,
            "speaker": "SPEAKER_00",
            "source_text": "One two three four five",
            "km_text": "សួស្តី អ្នកទាំងអស់គ្នា ថ្ងៃនេះ សប្បាយ ណាស់",
        },
        {
            "start": 1.5,
            "end": 2.4,
            "speaker": "SPEAKER_01",
            "source_text": "Welcome back",
            "km_text": "សូមស្វាគមន៍ មកវិញ",
        },
    ]
    cfg = {
        "style": "neon",
        "font_name": "Kantumruy Pro",
        "font_size": 28,
        "position": "custom",
        "align": "left",
        "custom_x": 0.25,
        "custom_y": 0.72,
        "text_color": "#38bdf8",
        "outline_color": "#0284c7",
        "outline_width": 4,
        "shadow_depth": 2,
        "box": True,
        "box_color": "#0f172a",
        "box_opacity": 0.75,
        "animation": "bounce",
        "per_speaker_colors": True,
        "dual_order": "src_top",
        "chunk_words": 2,
    }
    ass_text = subtitles.build_ass_subtitle_text(
        segments, dual=True, subtitle_config=cfg
    )
    assert r"\an4\pos(480,778)" in ass_text
    assert r"\fscx72\fscy72" in ass_text
    assert r"\1c&HFFFFFF&" in ass_text
    assert r"\1c&H4CE0FF&" in ass_text  # SPEAKER_01 gets 2nd palette color (#ffe04c -> 4CE0FF)
    assert ass_text.count("Dialogue:") >= 4  # chunk_words=2 split first line into 3 cues

    # Soft subtitle CC muxing command includes mov_text without forcing video re-encode
    srt_path = tmp_path / "cc.srt"
    srt_path.write_text("1\n00:00:00,000 --> 00:00:01,000\nសួស្តី\n", encoding="utf-8")
    soft_cmd = merge.build_merge_cmd(
        video_path=Path("in.mp4"),
        dubbed_audio_path=Path("dub.wav"),
        output_video_path=Path("out.mp4"),
        soft_subtitle_path=srt_path,
    )
    assert "-c:v" in soft_cmd and soft_cmd[soft_cmd.index("-c:v") + 1] == "copy"
    assert "-c:s" in soft_cmd and soft_cmd[soft_cmd.index("-c:s") + 1] == "mov_text"

    # Real FFmpeg quick burn-only CLI test (burns ASS + embeds soft CC while copying audio)
    if shutil.which("ffmpeg") is not None:
        in_vid = tmp_path / "in.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=black:s=320x180:d=1.2:r=24",
                "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-t", "1.2",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", str(in_vid),
            ],
            check=True,
            capture_output=True,
        )
        tjson = tmp_path / "translated.json"
        tjson.write_text(json.dumps({"segments": segments}, ensure_ascii=False), encoding="utf-8")
        out_vid = tmp_path / "burned.mp4"
        rc = subtitles.main([
            str(tjson),
            "--burn-video", str(in_vid),
            "-o", str(out_vid),
            "--dual",
            "--soft-subtitles",
            "--subtitle-config", json.dumps(cfg),
        ])
        assert rc == 0
        assert out_vid.is_file() and out_vid.stat().st_size > 0
        assert subtitles.probe_video_dimensions(in_vid) == (320, 180)

        # Verify font_size scales burned subtitle height accurately and matches 1:1 ratio (~4% at fs=17)
        in_hd = tmp_path / "hd.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=black:s=640x360:d=0.5:r=10",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(in_hd),
            ],
            check=True,
            capture_output=True,
        )
        heights: dict[int, int] = {}
        for fs in (17, 44):
            ass_f = tmp_path / f"sz_{fs}.ass"
            ass_f.write_text(
                subtitles.build_ass_subtitle_text(
                    [{"start": 0.0, "end": 0.5, "speaker": "SPEAKER_00", "km_text": "សួស្តីអ្នកទាំងអស់គ្នា"}],
                    play_res_x=640,
                    play_res_y=360,
                    subtitle_config={"font_size": fs, "style": "classic", "text_color": "#ffffff", "box": False},
                ),
                encoding="utf-8",
            )
            sf = (
                f"subtitles='{merge.escape_subtitles_filter_path(ass_f)}'"
                f":fontsdir='{merge.escape_subtitles_filter_path(merge.BUNDLED_SUBTITLE_FONTS_DIR)}'"
            )
            raw = subprocess.run(
                ["ffmpeg", "-y", "-i", str(in_hd), "-vf", sf, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                check=True,
                capture_output=True,
            ).stdout
            ys = [y for y in range(360) for x in range(640) if raw[(y * 640 + x) * 3] > 100]
            heights[fs] = (max(ys) - min(ys) + 1) if ys else 0
        assert heights[17] >= 12
        assert heights[44] >= int(heights[17] * 2.2)
