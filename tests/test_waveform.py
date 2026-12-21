"""Tests for waveform peak extraction CLI and helpers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pipeline import audio, waveform


def test_compute_peaks_from_pcm16_normalizes_and_bins() -> None:
    sr = 8000
    first_half = np.full(sr // 2, 16384, dtype=np.int16)
    second_half = np.zeros(sr // 2, dtype=np.int16)
    peaks = waveform.compute_peaks_from_pcm16(
        np.concatenate([first_half, second_half]),
        bins=4,
    )
    assert len(peaks) == 4
    assert peaks[0] == pytest.approx(1.0, abs=0.01)
    assert peaks[1] == pytest.approx(1.0, abs=0.01)
    assert peaks[2] == 0.0
    assert peaks[3] == 0.0


def test_extract_video_waveform_real_ffmpeg_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    wav_path = tmp_path / "tone.wav"
    sr = 8000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    samples = np.concatenate(
        [
            (np.sin(2 * np.pi * 440 * t) * 16000).astype(np.int16),
            np.zeros(sr, dtype=np.int16),
        ]
    )
    audio.write_pcm16_mono_wav(samples, wav_path, sample_rate=sr)

    code = waveform.main([str(wav_path), "--bins", "8", "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["bins"] == 8
    assert payload["duration"] == pytest.approx(2.0, abs=0.05)
    assert max(payload["peaks"][:4]) > 0.8
    assert max(payload["peaks"][4:]) == 0.0
