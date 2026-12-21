"""Tests for 9:16 vertical Shorts / TikTok exporter (pipeline.shorts)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from pipeline import shorts


def _make_landscape_video(target_mp4: Path, duration_sec: float = 1.2) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c=navy:s=320x180:d={duration_sec}",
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


def test_build_vertical_short_cmd_contains_blur_and_overlay() -> None:
    cmd = shorts.build_vertical_short_cmd(
        Path("in.mp4"), Path("short.mp4"), width=1080, height=1920
    )
    assert "-filter_complex" in cmd
    fc = cmd[cmd.index("-filter_complex") + 1]
    assert "scale=1080:1920" in fc
    assert "boxblur=" in fc
    assert "overlay=(W-w)/2:(H-h)/2" in fc


def test_shorts_cli_real_ffmpeg_renders_9x16_with_khmer_subs(tmp_path: Path) -> None:
    src = tmp_path / "landscape.mp4"
    out = tmp_path / "vertical_short.mp4"
    tr = tmp_path / "translated_km.json"
    _make_landscape_video(src, duration_sec=1.2)
    tr.write_text(
        json.dumps(
            {
                "segments": [
                    {
                        "start": 0.0,
                        "end": 1.1,
                        "speaker": "SPEAKER_00",
                        "source_text": "Hello",
                        "km_text": "សួស្តីអ្នកទាំងអស់គ្នា",
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    code = shorts.main(
        [
            str(src),
            "-o",
            str(out),
            "--translated-json",
            str(tr),
            "--width",
            "360",
            "--height",
            "640",
        ]
    )
    assert code == 0
    assert out.is_file() and out.stat().st_size > 0

    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert probe.stdout.strip() == "360,640"
