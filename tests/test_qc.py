"""Tests for post-render QC checks (pipeline.qc)."""

from __future__ import annotations

from pathlib import Path

import pytest

from pipeline import qc


def _clean_metrics() -> dict[str, object]:
    return {
        "outputExists": True,
        "fileSizeMb": 12.5,
        "sourceDuration": 10.0,
        "outputDuration": 10.1,
        "durationDelta": 0.1,
        "videoStreams": 1,
        "audioStreams": 1,
        "integratedLufs": -16.0,
        "peakDb": -1.5,
        "maxDriftSec": 0.05,
    }


def test_evaluate_render_qc_passes_clean_render() -> None:
    result = qc.evaluate_render_qc(_clean_metrics())

    assert result["status"] == "pass"
    statuses = {check["id"]: check["status"] for check in result["checks"]}
    assert statuses["file"] == "pass"
    assert statuses["video"] == "pass"
    assert statuses["audio"] == "pass"
    assert statuses["audibility"] == "pass"
    assert statuses["loudness"] == "pass"
    assert statuses["duration"] == "pass"
    assert statuses["sync"] == "pass"
    assert "10.1s" in result["summary"]


def test_evaluate_render_qc_fails_silent_output_and_missing_subtitles() -> None:
    metrics = _clean_metrics()
    metrics.update(
        {
            "outputDuration": 14.0,
            "durationDelta": 4.0,
            "audioStreams": 0,
            "peakDb": -75.0,
            "maxDriftSec": 1.4,
        }
    )

    result = qc.evaluate_render_qc(
        metrics,
        subtitles_expected=True,
        subtitles_found=False,
    )

    assert result["status"] == "fail"
    statuses = {check["id"]: check["status"] for check in result["checks"]}
    assert statuses["audio"] == "fail"
    assert statuses["duration"] == "fail"
    assert statuses["subtitles"] == "fail"
    assert statuses["sync"] == "fail"


def test_evaluate_render_qc_warns_when_metrics_unavailable() -> None:
    result = qc.evaluate_render_qc(
        {
            "outputExists": True,
            "fileSizeMb": 1.0,
            "videoStreams": None,
            "audioStreams": None,
        }
    )

    assert result["status"] == "warn"
    statuses = {check["id"]: check["status"] for check in result["checks"]}
    assert statuses["video"] == "warn"
    assert statuses["audio"] == "warn"
    assert statuses["duration"] == "warn"


def test_parse_ebur128_summary() -> None:
    stderr = """
[Parsed_ebur128_0 @ 000001] t: 0.099977   TARGET:-23 LUFS    M: -120.7 S:-120.7     I: -70.0 LUFS       LRA:  0.0 LU
[Parsed_ebur128_0 @ 000001] t: 1.999977   TARGET:-23 LUFS    M: -21.8 S:-120.7     I: -21.8 LUFS       LRA:  0.0 LU
[Parsed_ebur128_0 @ 000001] Summary:

  Integrated loudness:
    I:         -15.7 LUFS
    Threshold: -26.5 LUFS

  Loudness range:
    LRA:         7.4 LU
    Threshold: -36.5 LUFS

  True peak:
    Peak:       -1.2 dBFS
"""

    assert qc.parse_ebur128(stderr) == (-15.7, -1.2)


def test_parse_volumedetect_max_volume() -> None:
    stderr = """
[Parsed_volumedetect_0 @ 000001] mean_volume: -21.4 dB
[Parsed_volumedetect_0 @ 000001] max_volume: -3.0 dB
"""

    assert qc.parse_volumedetect(stderr) == -3.0


def test_parse_ffprobe_payload_counts_streams() -> None:
    raw = """
    {
      "format": {"duration": "12.345"},
      "streams": [
        {"codec_type": "video"},
        {"codec_type": "audio"},
        {"codec_type": "audio"}
      ]
    }
    """

    duration, video_streams, audio_streams = qc.parse_ffprobe_payload(raw)

    assert duration == pytest.approx(12.345)
    assert video_streams == 1
    assert audio_streams == 2


def test_collect_render_qc_missing_file(tmp_path: Path) -> None:
    result = qc.collect_render_qc(tmp_path / "missing.mp4")

    assert result["status"] == "fail"
    statuses = {check["id"]: check["status"] for check in result["checks"]}
    assert statuses["file"] == "fail"


def test_collect_render_qc_uses_probe_and_loudness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "dubbed.mp4"
    output.write_bytes(b"MP4")

    monkeypatch.setattr(qc.shutil, "which", lambda name: f"/fake/{name}")

    def fake_probe(path: Path, _ffprobe: str) -> tuple[float, int, int]:
        duration = 10.0 if path.name == "source.mp4" else 10.2
        return duration, 1, 1

    monkeypatch.setattr(qc, "_probe_media", fake_probe)
    monkeypatch.setattr(qc, "_measure_loudness", lambda _path, _ffmpeg: (-16.0, -1.5))

    result = qc.collect_render_qc(
        output,
        source_video=output,
        max_drift_sec=0.1,
    )

    assert result["status"] == "pass"
    assert result["metrics"]["outputDuration"] == 10.2
    assert result["metrics"]["integratedLufs"] == -16.0
    assert result["metrics"]["peakDb"] == -1.5
