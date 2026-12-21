"""Tests for fast audio-only dub mix preview (pipeline.preview_mix)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pipeline import audio, merge, preview_mix


def test_build_audio_mix_cmd_and_render_mix_preview(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    video = tmp_path / "clip.mp4"
    dub_wav = tmp_path / "dub.wav"
    out_wav = tmp_path / "preview_mix.wav"
    video.write_bytes(b"video")
    audio.write_pcm16_mono_wav(np.zeros(24000, dtype=np.int16), dub_wav, sample_rate=24000)

    cmd = merge.build_audio_mix_cmd(
        video_path=video,
        dubbed_audio_path=dub_wav,
        output_wav_path=out_wav,
        bg_volume=0.25,
        duck=True,
        dub_volume=1.2,
        normalize_dub=True,
    )
    assert "-vn" in cmd
    assert "-filter_complex" in cmd
    fc = cmd[cmd.index("-filter_complex") + 1]
    assert "sidechaincompress" in fc
    assert "loudnorm" in fc
    assert "volume=1.200" in fc

    tjson = tmp_path / "translated_km.json"
    tjson.write_text(
        json.dumps(
            {
                "duration": 1.0,
                "segments": [
                    {"start": 0.0, "end": 0.8, "speaker": "SPEAKER_00", "km_text": "សួស្តី"}
                ],
            }
        ),
        encoding="utf-8",
    )

    def fake_run_m3(**kwargs: object) -> list[dict[str, object]]:
        out = Path(str(kwargs["output_wav_path"]))
        audio.write_pcm16_mono_wav(
            np.full(24000, 300, dtype=np.int16), out, sample_rate=24000
        )
        return [{"status": "ok", "segment_count": 1}]

    def fake_mix(
        video_path: Path,
        dubbed_audio_path: Path,
        output_wav_path: Path,
        **_kwargs: object,
    ) -> Path:
        assert video_path == video.resolve()
        assert dubbed_audio_path.is_file()
        return audio.write_pcm16_mono_wav(
            np.full(24000, 400, dtype=np.int16), output_wav_path, sample_rate=24000
        )

    monkeypatch.setattr(preview_mix, "run_m3", fake_run_m3)
    monkeypatch.setattr(preview_mix, "mix_dub_audio_preview", fake_mix)

    code = preview_mix.main(
        [
            "--video",
            str(video),
            "--translated-json",
            str(tjson),
            "-o",
            str(out_wav),
            "--bg-volume",
            "0.2",
            "--duck",
            "--no-fit-gaps",
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["segment_count"] == 1
    assert payload["duration"] == pytest.approx(1.0, abs=0.05)
    assert out_wav.is_file()
