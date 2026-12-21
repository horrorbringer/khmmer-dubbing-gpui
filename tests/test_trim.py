"""Tests for frame-accurate video cutting and segment timestamp remapping (pipeline.trim)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from pipeline import trim


def _make_sample_video(target_mp4: Path, duration_sec: float = 4.0) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c=navy:s=160x120:d={duration_sec}",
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


def test_normalize_and_compute_keep_ranges() -> None:
    cuts = trim.normalize_cut_ranges([(5.0, 7.0), (1.0, 2.5), (2.4, 3.0)], duration=10.0)
    assert cuts == [(1.0, 3.0), (5.0, 7.0)]

    keeps = trim.compute_keep_ranges(cuts, duration=10.0)
    assert keeps == [(0.0, 1.0), (3.0, 5.0), (7.0, 10.0)]

    with pytest.raises(ValueError, match="entire video"):
        trim.compute_keep_ranges([(0.0, 10.0)], duration=10.0)


def test_remap_segments_after_cuts_drops_clips_and_shifts() -> None:
    segments = [
        {"start": 0.2, "end": 1.8, "speaker": "SPEAKER_00", "km_text": "Intro"},
        {"start": 2.2, "end": 3.5, "speaker": "SPEAKER_00", "km_text": "Removed middle"},
        {"start": 3.8, "end": 5.2, "speaker": "SPEAKER_01", "km_text": "Partially clipped"},
        {"start": 6.0, "end": 8.0, "speaker": "SPEAKER_01", "km_text": "Shifted tail"},
    ]
    # Cut out [2.0, 4.0] (2.0s removed)
    remapped = trim.remap_segments_after_cuts(segments, [(2.0, 4.0)], duration=10.0)
    assert len(remapped) == 3
    assert remapped[0]["start"] == 0.2 and remapped[0]["end"] == 1.8
    assert remapped[1]["km_text"] == "Partially clipped"
    assert remapped[1]["start"] == 2.0 and remapped[1]["end"] == 3.2
    assert remapped[2]["km_text"] == "Shifted tail"
    assert remapped[2]["start"] == 4.0 and remapped[2]["end"] == 6.0


def test_trim_cli_real_ffmpeg_cuts_video_and_remaps_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    src = tmp_path / "source.mp4"
    out = tmp_path / "trimmed.mp4"
    tr = tmp_path / "translated_km.json"
    _make_sample_video(src, duration_sec=4.0)
    tr.write_text(
        json.dumps(
            {
                "duration": 4.0,
                "segments": [
                    {"start": 0.1, "end": 0.9, "speaker": "SPEAKER_00", "km_text": "ដើម"},
                    {"start": 1.2, "end": 2.4, "speaker": "SPEAKER_00", "km_text": "កាត់ចោល"},
                    {"start": 2.7, "end": 3.8, "speaker": "SPEAKER_01", "km_text": "ចុង"},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    code = trim.main(
        [
            str(src),
            "-o",
            str(out),
            "--cuts",
            "[[1.0, 2.5]]",
            "--translated-json",
            str(tr),
            "--json-output",
        ]
    )
    assert code == 0
    assert out.is_file() and out.stat().st_size > 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["removed_duration"] == pytest.approx(1.5, abs=0.1)
    assert payload["kept_duration"] == pytest.approx(2.5, abs=0.2)
    assert len(payload["segments"]) == 2
    assert payload["segments"][0]["km_text"] == "ដើម"
    assert payload["segments"][1]["km_text"] == "ចុង"
    assert payload["segments"][1]["start"] == pytest.approx(1.2, abs=0.05)

    trimmed_dur, has_audio = trim.probe_video_info(out)
    assert has_audio is True
    assert trimmed_dur == pytest.approx(2.5, abs=0.25)
