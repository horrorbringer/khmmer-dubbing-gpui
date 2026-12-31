"""Tests for Milestone 4 (video + dubbed_audio.wav -> dubbed_video.mp4)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from pipeline import audio, m4_merge, merge


def _make_sample_video(target_mp4: Path, duration_sec: float = 1.5) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c=blue:s=160x120:d={duration_sec}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={duration_sec}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(target_mp4),
        ],
        check=True,
        capture_output=True,
    )


def test_build_merge_cmd_replace_and_duck_modes() -> None:
    replace_cmd = merge.build_merge_cmd(
        Path("in.mp4"), Path("dub.wav"), Path("out.mp4"), bg_volume=0.0
    )
    assert "-filter_complex" not in replace_cmd
    assert "copy" in replace_cmd
    # Automatic transparent studio vocal polish chain is applied by default.
    assert "-af" in replace_cmd
    af_expr = replace_cmd[replace_cmd.index("-af") + 1]
    assert "highpass=f=85" in af_expr
    assert "lowpass=f=10000" in af_expr
    assert "equalizer=f=950:t=q:w=1.4:g=-1.2" in af_expr
    assert "equalizer=f=2900:t=q:w=1.4:g=-1.0" in af_expr
    assert "equalizer=f=4500:t=q:w=1.6:g=0.6" in af_expr
    assert "deesser=" in af_expr
    assert "acompressor=" in af_expr
    assert "alimiter=" in af_expr
    assert "-ar" in replace_cmd
    assert replace_cmd[replace_cmd.index("-ar") + 1] == "48000"

    duck_cmd = merge.build_merge_cmd(
        Path("in.mp4"),
        Path("dub.wav"),
        Path("out.mp4"),
        bg_volume=0.2,
        duck=True,
        video_has_audio=True,
    )
    assert "-filter_complex" in duck_cmd
    assert any("sidechaincompress" in part for part in duck_cmd)


def test_build_merge_cmd_rejects_invalid_volume() -> None:
    with pytest.raises(ValueError, match="bg_volume"):
        merge.build_merge_cmd(
            Path("in.mp4"), Path("dub.wav"), Path("out.mp4"), bg_volume=-0.1
        )


def test_merge_dubbed_audio_missing_inputs(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Input video not found"):
        merge.merge_dubbed_audio(
            tmp_path / "missing.mp4", tmp_path / "dub.wav", tmp_path / "out.mp4"
        )

    video = tmp_path / "in.mp4"
    video.write_bytes(b"fake")
    with pytest.raises(FileNotFoundError, match="Dubbed audio file not found"):
        merge.merge_dubbed_audio(
            video, tmp_path / "missing.wav", tmp_path / "out.mp4"
        )


def test_m4_cli_real_ffmpeg_replace_and_duck(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    video = tmp_path / "clip.mp4"
    dub_wav = tmp_path / "dub.wav"
    _make_sample_video(video, duration_sec=1.5)
    audio.write_pcm16_mono_wav(
        np.full(24000, 1000, dtype=np.int16), dub_wav, sample_rate=24000
    )

    out_replace = tmp_path / "out_replace.mp4"
    assert m4_merge.main([str(video), str(dub_wav), "-o", str(out_replace)]) == 0
    assert out_replace.is_file() and out_replace.stat().st_size > 0
    assert merge.has_audio_stream(out_replace)

    out_duck = tmp_path / "out_duck.mp4"
    assert (
        m4_merge.main(
            [
                str(video),
                str(dub_wav),
                "-o",
                str(out_duck),
                "--bg-volume",
                "0.15",
                "--duck",
            ]
        )
        == 0
    )
    assert out_duck.is_file() and out_duck.stat().st_size > 0
    assert merge.has_audio_stream(out_duck)

    stdout = capsys.readouterr().out
    assert "Wrote dubbed video [replace]" in stdout
    assert "Wrote dubbed video [duck+mix(bg=0.15)]" in stdout


def test_m4_cli_real_ffmpeg_burn_khmer_subtitles(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    dub_wav = tmp_path / "dub.wav"
    sub_srt = tmp_path / "khmer.srt"
    out_burned = tmp_path / "out_burned.mp4"

    _make_sample_video(video, duration_sec=1.5)
    audio.write_pcm16_mono_wav(
        np.full(24000, 1000, dtype=np.int16), dub_wav, sample_rate=24000
    )
    sub_srt.write_text(
        "1\n00:00:00,000 --> 00:00:01,500\nសួស្តី\n",
        encoding="utf-8",
    )

    assert (
        m4_merge.main(
            [
                str(video),
                str(dub_wav),
                "-o",
                str(out_burned),
                "--subtitles",
                str(sub_srt),
                "--burn-subtitles",
            ]
        )
        == 0
    )
    assert out_burned.is_file() and out_burned.stat().st_size > 0


def test_build_merge_cmd_uses_external_bg_audio() -> None:
    cmd = merge.build_merge_cmd(
        Path("in.mp4"),
        Path("dub.wav"),
        Path("out.mp4"),
        bg_volume=0.25,
        duck=True,
        video_has_audio=True,
        bg_audio_path=Path("instrumental.wav"),
    )
    assert "instrumental.wav" in cmd
    assert "[2:a:0]aresample=48000,volume=0.250[bg];" in " ".join(cmd)


def test_build_merge_cmd_dub_gain_normalize_and_subtitle_style() -> None:
    cmd = merge.build_merge_cmd(
        Path("in.mp4"),
        Path("dub.wav"),
        Path("out.mp4"),
        bg_volume=0.0,
        subtitle_path=Path("sub.srt"),
        burn_subtitles=True,
        dub_volume=1.5,
        normalize_dub=True,
        subtitle_font_size=26,
        subtitle_margin_v=48,
        subtitle_outline=3,
    )
    joined = " ".join(cmd)
    assert "loudnorm=I=-16:TP=-1.5:LRA=11,volume=1.500" in joined
    assert "FontSize=26,MarginV=48,Outline=3" in joined
    assert "FontName=Kantumruy Pro" in joined
    assert "fontsdir=" in joined


def test_m4_cli_real_ffmpeg_normalize_and_burn_style(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    dub_wav = tmp_path / "dub.wav"
    sub_srt = tmp_path / "khmer.srt"
    out_mp4 = tmp_path / "out_styled.mp4"

    _make_sample_video(video, duration_sec=1.5)
    audio.write_pcm16_mono_wav(
        np.full(24000, 1200, dtype=np.int16), dub_wav, sample_rate=24000
    )
    sub_srt.write_text(
        "1\n00:00:00,000 --> 00:00:01,500\nសួស្តី\n",
        encoding="utf-8",
    )

    code = m4_merge.main(
        [
            str(video),
            str(dub_wav),
            "-o",
            str(out_mp4),
            "--dub-volume",
            "1.4",
            "--normalize-dub",
            "--subtitles",
            str(sub_srt),
            "--burn-subtitles",
            "--subtitle-font-size",
            "26",
            "--subtitle-margin-v",
            "48",
        ]
    )
    assert code == 0
    assert out_mp4.is_file() and out_mp4.stat().st_size > 0
    # Verify normalized output stays locked to 48 kHz AAC (never 96 kHz from loudnorm 192 kHz).
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=sample_rate",
            "-of",
            "csv=p=0",
            str(out_mp4),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert probe.stdout.strip() == "48000"


def test_merge_real_ffmpeg_blur_and_solid_cover_region(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    dub_wav = tmp_path / "dub.wav"
    sub_srt = tmp_path / "khmer.srt"
    out_blur = tmp_path / "out_blur.mp4"
    out_solid = tmp_path / "out_solid.mp4"

    _make_sample_video(video, duration_sec=1.2)
    audio.write_pcm16_mono_wav(
        np.full(24000, 1200, dtype=np.int16), dub_wav, sample_rate=24000
    )
    sub_srt.write_text(
        "1\n00:00:00,000 --> 00:00:01,200\nសួស្តី\n",
        encoding="utf-8",
    )

    # Gaussian blur strip + burned subtitles + background audio mixing together
    merge.merge_dubbed_audio(
        video_path=video,
        dubbed_audio_path=dub_wav,
        output_video_path=out_blur,
        bg_volume=0.2,
        duck=True,
        subtitle_path=sub_srt,
        burn_subtitles=True,
        blur_region={"enabled": True, "x": 0.0, "y": 0.80, "w": 1.0, "h": 0.16, "mode": "blur", "strength": 16},
    )
    assert out_blur.is_file() and out_blur.stat().st_size > 0

    # Solid black cover bar (e.g. top-left logo mask) without subtitles
    merge.merge_dubbed_audio(
        video_path=video,
        dubbed_audio_path=dub_wav,
        output_video_path=out_solid,
        bg_volume=0.0,
        blur_region={"enabled": True, "x": 0.02, "y": 0.02, "w": 0.24, "h": 0.10, "mode": "solid"},
    )
    assert out_solid.is_file() and out_solid.stat().st_size > 0

    # Rotated elliptical mosaic + opacity + feather + invert + time window + rounded solid + box blur
    out_rot_multi = tmp_path / "out_rot_multi.mp4"
    merge.merge_dubbed_audio(
        video_path=video,
        dubbed_audio_path=dub_wav,
        output_video_path=out_rot_multi,
        bg_volume=0.0,
        blur_region=[
            {
                "enabled": True,
                "x": 0.25,
                "y": 0.20,
                "w": 0.35,
                "h": 0.18,
                "angle": 25.0,
                "mode": "mosaic",
                "shape": "ellipse",
                "strength": 14,
                "opacity": 0.75,
                "feather": 6,
                "invert": True,
                "start_time": 0.1,
                "end_time": 0.8,
            },
            {
                "enabled": True,
                "x": 0.05,
                "y": 0.78,
                "w": 0.90,
                "h": 0.16,
                "angle": -10.0,
                "mode": "solid",
                "shape": "rounded",
                "opacity": 0.65,
                "color": "#0f172a",
            },
            {
                "enabled": True,
                "x": 0.68,
                "y": 0.05,
                "w": 0.26,
                "h": 0.16,
                "mode": "box",
                "shape": "rect",
                "strength": 12,
                "opacity": 0.85,
                "feather": 4,
            },
        ],
    )
    assert out_rot_multi.is_file() and out_rot_multi.stat().st_size > 0


def test_build_merge_cmd_enforces_pts_and_bg_clock_sync() -> None:
    replace_cmd = merge.build_merge_cmd(
        Path("in.mp4"), Path("dub.wav"), Path("out.mp4"), bg_volume=0.0
    )
    assert "-avoid_negative_ts" in replace_cmd
    assert replace_cmd[replace_cmd.index("-avoid_negative_ts") + 1] == "make_zero"
    af_expr = replace_cmd[replace_cmd.index("-af") + 1]
    assert "aresample=48000:async=1:first_pts=0" in af_expr

    mix_cmd = merge.build_merge_cmd(
        Path("in.mp4"),
        Path("dub.wav"),
        Path("out.mp4"),
        bg_volume=0.2,
        duck=True,
        video_has_audio=True,
    )
    fc_expr = mix_cmd[mix_cmd.index("-filter_complex") + 1]
    assert "[0:a:0]aresample=48000:async=1:first_pts=0,volume=0.200" in fc_expr
    assert "equalizer=f=1200:t=q:w=0.8:g=-4.5" in fc_expr
    assert "aresample=48000:async=1:first_pts=0,asplit=2[fg1][fg2];" in fc_expr
    assert "alimiter=limit=0.95:attack=5:release=50[aout]" in fc_expr
