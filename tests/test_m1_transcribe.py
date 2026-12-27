"""Tests for Milestone 1 (video -> audio -> transcript.json)."""

from __future__ import annotations

import json
import shutil
import subprocess
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pipeline import audio, m1_transcribe, transcribe


def _make_sample_video(target_mp4: Path, duration_sec: float = 1.0) -> None:
    """Create a tiny valid MP4 with a silent/sine audio track via FFmpeg."""
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c=black:s=160x120:d={duration_sec}",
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
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def test_build_extract_audio_cmd() -> None:
    cmd = audio.build_extract_audio_cmd(
        Path("in.mp4"), Path("out.wav"), sample_rate=16000
    )
    assert cmd[0] == "ffmpeg"
    assert "-vn" in cmd
    assert "pcm_s16le" in cmd
    assert "16000" in cmd
    assert cmd[-1] == "out.wav"


def test_extract_audio_missing_video(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Input video not found"):
        audio.extract_audio(tmp_path / "missing.mp4", tmp_path / "out.wav")


def test_extract_audio_missing_ffmpeg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    monkeypatch.setattr(audio.shutil, "which", lambda _name: None)

    with pytest.raises(RuntimeError, match="FFmpeg executable not found"):
        audio.extract_audio(video, tmp_path / "out.wav")


def test_extract_audio_real_ffmpeg(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    wav_out = tmp_path / "extracted.wav"
    _make_sample_video(video, duration_sec=1.0)

    result_path = audio.extract_audio(video, wav_out)
    assert result_path == wav_out
    assert wav_out.is_file()

    with wave.open(str(wav_out), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 16000
        assert wf.getsampwidth() == 2


def test_transcribe_audio_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Input audio file not found"):
        transcribe.transcribe_audio(tmp_path / "missing.wav")


def test_transcribe_audio_formats_segments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wav_path = tmp_path / "audio.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 1600)

    fake_segments = [
        SimpleNamespace(start=0.1234, end=1.4567, text="  Hello world.  "),
        SimpleNamespace(start=1.5, end=2.0, text="   "),
        SimpleNamespace(start=2.1, end=3.5, text="Second line."),
    ]
    fake_info = SimpleNamespace(
        language="en", language_probability=0.98765, duration=3.6
    )

    class FakeModel:
        def transcribe(self, audio_data: object, language: str | None = None, vad_filter: bool = True):
            assert isinstance(audio_data, np.ndarray)
            assert audio_data.dtype == np.float32
            assert audio_data.shape == (1600,)
            assert language is None
            assert vad_filter is True
            return iter(fake_segments), fake_info

    monkeypatch.setattr(
        transcribe, "_create_whisper_model", lambda **_kwargs: FakeModel()
    )

    result = transcribe.transcribe_audio(wav_path, model_size="base")
    assert result["language"] == "en"
    assert result["language_probability"] == 0.9877
    assert result["duration"] == 3.6
    assert result["model"] == "base"
    assert result["segments"] == [
        {
            "start": 0.123,
            "end": 1.457,
            "speaker": "SPEAKER_00",
            "text": "Hello world.",
        },
        {
            "start": 2.1,
            "end": 3.5,
            "speaker": "SPEAKER_00",
            "text": "Second line.",
        },
    ]


def test_m1_cli_end_to_end_with_mock_asr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    video = tmp_path / "sample.mp4"
    out_json = tmp_path / "out" / "transcript.json"
    _make_sample_video(video, duration_sec=1.0)

    def fake_transcribe(
        audio_path: Path,
        model_size: str = "base",
        language: str | None = None,
    ) -> dict[str, object]:
        assert audio_path.is_file()
        assert model_size == "tiny"
        assert language == "en"
        return {
            "language": "en",
            "language_probability": 0.99,
            "duration": 1.0,
            "model": model_size,
            "segments": [
                {
                    "start": 0.0,
                    "end": 1.0,
                    "speaker": "SPEAKER_00",
                    "text": "Test speech.",
                }
            ],
        }

    monkeypatch.setattr(m1_transcribe, "transcribe_audio", fake_transcribe)

    exit_code = m1_transcribe.main(
        [str(video), "-o", str(out_json), "--model", "tiny", "--language", "en"]
    )
    assert exit_code == 0
    assert out_json.is_file()
    assert not video.with_suffix(".wav").exists()

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["source_video"] == str(video.resolve())
    assert len(payload["segments"]) == 1
    assert payload["segments"][0]["speaker"] == "SPEAKER_00"

    stdout = capsys.readouterr().out
    assert "Wrote 1 segment(s)" in stdout


def test_transcribe_snaps_timestamps_to_word_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wav_path = tmp_path / "speech.wav"
    audio.write_pcm16_mono_wav(
        np.zeros(int(16000 * 2.5), dtype=np.int16), wav_path, sample_rate=16000
    )

    captured_kwargs: dict[str, object] = {}

    class FakeModel:
        def transcribe(
            self,
            _audio: object,
            language: str | None = None,
            vad_filter: bool = True,
            beam_size: int = 5,
            word_timestamps: bool = False,
        ):
            captured_kwargs.update(
                {
                    "language": language,
                    "vad_filter": vad_filter,
                    "beam_size": beam_size,
                    "word_timestamps": word_timestamps,
                }
            )
            segs = [
                SimpleNamespace(
                    start=0.0,
                    end=2.2,
                    text=" Hello world ",
                    words=[
                        SimpleNamespace(start=0.45, end=0.90),
                        SimpleNamespace(start=0.95, end=1.42),
                    ],
                )
            ]
            info = SimpleNamespace(language="en", language_probability=0.99, duration=2.5)
            return iter(segs), info

    monkeypatch.setattr(transcribe, "_create_whisper_model", lambda **_kw: FakeModel())

    result = transcribe.transcribe_audio(wav_path)
    assert captured_kwargs["word_timestamps"] is True
    assert result["segments"][0]["start"] == 0.45
    assert result["segments"][0]["end"] == 1.42


def test_extract_audio_preserves_delayed_audio_offset(tmp_path: Path) -> None:
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")

    delayed_video = tmp_path / "delayed.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=160x120:d=1.6",
            "-f",
            "lavfi",
            "-itsoffset",
            "0.4",
            "-i",
            "sine=f=440:d=1.2",
            "-shortest",
            str(delayed_video),
        ],
        check=True,
        capture_output=True,
    )

    out_wav = audio.extract_audio(delayed_video, tmp_path / "out.wav", sample_rate=16000)
    samples = audio.load_pcm16_mono_wav(out_wav, expected_rate=16000)
    import numpy as np

    active = np.flatnonzero(np.abs(samples) > 0.01)
    assert active.size > 0
    first_sound_sec = float(active[0]) / 16000.0
    assert 0.35 <= first_sound_sec <= 0.50


def test_transcribe_groq_posts_verbose_json_and_normalizes_segments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx

    wav_path = tmp_path / "clip.wav"
    audio.write_pcm16_mono_wav(
        np.zeros(16000 * 2, dtype=np.int16), wav_path, sample_rate=16000
    )
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_123")
    monkeypatch.delenv("KHMER_DUB_ASR_CONFIG", raising=False)

    captured: dict[str, object] = {}

    class FakeResponse:
        status_code = 200

        def json(self) -> dict[str, object]:
            return {
                "language": "english",
                "duration": 2.0,
                "segments": [
                    {"start": 0.1, "end": 1.2, "text": "  Hello from Groq. "},
                    {"start": 1.3, "end": 1.9, "text": "   "},
                ],
            }

    def fake_post(url: str, **kwargs: object) -> FakeResponse:
        captured["url"] = url
        captured["headers"] = kwargs.get("headers")
        captured["data"] = kwargs.get("data")
        files = kwargs.get("files") or {}
        if isinstance(files, dict) and "file" in files:
            fname, fh, mime = files["file"]
            captured["file"] = (fname, len(fh.read()), mime)
        return FakeResponse()

    monkeypatch.setattr(httpx, "post", fake_post)

    result = transcribe.transcribe_audio(wav_path, backend="groq", language="en")
    assert captured["url"] == "https://api.groq.com/openai/v1/audio/transcriptions"
    assert captured["headers"] == {"Authorization": "Bearer gsk_test_123"}
    assert captured["data"] == {
        "model": "whisper-large-v3-turbo",
        "response_format": "verbose_json",
        "timestamp_granularities[]": "segment",
        "language": "en",
    }
    assert captured["file"][0] == "clip.wav"
    assert captured["file"][2] == "audio/wav"
    assert result["backend"] == "groq"
    assert result["model"] == "whisper-large-v3-turbo"
    assert result["language"] == "en"
    assert result["segments"] == [
        {"start": 0.1, "end": 1.2, "speaker": "SPEAKER_00", "text": "Hello from Groq."}
    ]


def test_transcribe_openai_respects_custom_base_url_and_requires_key_for_official(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx

    wav_path = tmp_path / "clip.wav"
    audio.write_pcm16_mono_wav(
        np.zeros(16000, dtype=np.int16), wav_path, sample_rate=16000
    )
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("KHMER_DUB_ASR_CONFIG", raising=False)
    monkeypatch.delenv("KHMER_DUB_ASR_API_KEY", raising=False)

    with pytest.raises(ValueError, match="OpenAI ASR requires an API key"):
        transcribe.transcribe_audio(wav_path, backend="openai")

    captured: dict[str, object] = {}

    class FakeResponse:
        status_code = 200

        def json(self) -> dict[str, object]:
            return {
                "language": "chinese",
                "duration": 1.0,
                "text": "你好",
            }

    def fake_post(url: str, **kwargs: object) -> FakeResponse:
        captured["url"] = url
        captured["data"] = kwargs.get("data")
        return FakeResponse()

    monkeypatch.setattr(httpx, "post", fake_post)

    result = transcribe.transcribe_audio(
        wav_path,
        backend="openai",
        model_size="custom-whisper-v3",
        base_url="http://localhost:8080/v1/",
    )
    assert captured["url"] == "http://localhost:8080/v1/audio/transcriptions"
    assert captured["data"]["model"] == "custom-whisper-v3"
    assert result["backend"] == "openai"
    assert result["model"] == "custom-whisper-v3"
    assert result["language"] == "zh"
    assert result["segments"] == [
        {"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00", "text": "你好"}
    ]


def test_transcribe_gemini_reuses_llm_config_key_and_parses_structured_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx

    wav_path = tmp_path / "clip.wav"
    audio.write_pcm16_mono_wav(
        np.zeros(16000 * 3, dtype=np.int16), wav_path, sample_rate=16000
    )
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("KHMER_DUB_ASR_CONFIG", raising=False)
    monkeypatch.delenv("KHMER_DUB_ASR_API_KEY", raising=False)
    monkeypatch.setenv(
        "KHMER_DUB_LLM_CONFIG",
        json.dumps({"provider": "gemini", "api_key": "gem-shared-key"}),
    )

    captured: dict[str, object] = {}

    class FakeResponse:
        status_code = 200

        def json(self) -> dict[str, object]:
            return {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "language": "en",
                                            "segments": [
                                                {
                                                    "start": 0.25,
                                                    "end": 1.8,
                                                    "text": "First Gemini line.",
                                                },
                                                {
                                                    "start": 2.0,
                                                    "end": 4.5,
                                                    "text": "Clamped end.",
                                                },
                                            ],
                                        }
                                    )
                                }
                            ]
                        }
                    }
                ]
            }

    def fake_post(url: str, **kwargs: object) -> FakeResponse:
        captured["url"] = url
        captured["headers"] = kwargs.get("headers")
        captured["json"] = kwargs.get("json")
        return FakeResponse()

    monkeypatch.setattr(httpx, "post", fake_post)

    result = transcribe.transcribe_audio(wav_path, backend="gemini")
    assert (
        captured["url"]
        == "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
    )
    assert captured["headers"] == {
        "x-goog-api-key": "gem-shared-key",
        "Content-Type": "application/json",
    }
    payload = captured["json"]
    assert payload["generationConfig"]["responseMimeType"] == "application/json"
    inline_part = payload["contents"][0]["parts"][1]["inlineData"]
    assert inline_part["mimeType"] == "audio/wav"
    assert len(inline_part["data"]) > 0
    assert result["backend"] == "gemini"
    assert result["model"] == "gemini-2.5-flash"
    assert result["language"] == "en"
    assert result["duration"] == 3.0
    assert result["segments"] == [
        {
            "start": 0.25,
            "end": 1.8,
            "speaker": "SPEAKER_00",
            "text": "First Gemini line.",
        },
        {
            "start": 2.0,
            "end": 3.0,
            "speaker": "SPEAKER_00",
            "text": "Clamped end.",
        },
    ]


def test_transcribe_cloud_compresses_oversized_audio_to_mp3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx

    wav_path = tmp_path / "big.wav"
    audio.write_pcm16_mono_wav(
        np.zeros(16000, dtype=np.int16), wav_path, sample_rate=16000
    )
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_compress")
    monkeypatch.setattr(transcribe, "MAX_CLOUD_UPLOAD_BYTES", 1024)

    ffmpeg_cmds: list[list[str]] = []

    def fake_run_ffmpeg(cmd: list[str], _label: str) -> None:
        ffmpeg_cmds.append(cmd)
        out_mp3 = Path(cmd[-1])
        out_mp3.write_bytes(b"ID3" + b"\x00" * 100)

    captured_upload: dict[str, object] = {}

    class FakeResponse:
        status_code = 200

        def json(self) -> dict[str, object]:
            return {
                "language": "en",
                "duration": 1.0,
                "segments": [{"start": 0.0, "end": 1.0, "text": "Compressed OK."}],
            }

    def fake_post(url: str, **kwargs: object) -> FakeResponse:
        files = kwargs.get("files") or {}
        fname, fh, mime = files["file"]
        captured_upload["name"] = fname
        captured_upload["size"] = len(fh.read())
        captured_upload["mime"] = mime
        return FakeResponse()

    monkeypatch.setattr(transcribe, "run_ffmpeg", fake_run_ffmpeg)
    monkeypatch.setattr(httpx, "post", fake_post)

    result = transcribe.transcribe_audio(wav_path, backend="groq")
    assert len(ffmpeg_cmds) == 1
    assert "libmp3lame" in ffmpeg_cmds[0]
    assert captured_upload["name"].endswith(".mp3")
    assert captured_upload["mime"] == "audio/mpeg"
    assert captured_upload["size"] == 103
    assert result["segments"][0]["text"] == "Compressed OK."


def test_m1_cli_cloud_asr_preserves_diarize_and_gender(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx

    video = tmp_path / "clip.mp4"
    out_json = tmp_path / "transcript.json"
    _make_sample_video(video, duration_sec=1.0)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_diarize")

    class FakeResponse:
        status_code = 200

        def json(self) -> dict[str, object]:
            return {
                "language": "en",
                "duration": 1.0,
                "segments": [{"start": 0.0, "end": 1.0, "text": "Hello speaker."}],
            }

    monkeypatch.setattr(httpx, "post", lambda *_args, **_kwargs: FakeResponse())
    monkeypatch.setattr(
        m1_transcribe,
        "diarize_audio",
        lambda *_args, **_kwargs: [{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_01"}],
    )

    code = m1_transcribe.main(
        [str(video), "-o", str(out_json), "--asr-backend", "groq", "--diarize"]
    )
    assert code == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["backend"] == "groq"
    assert payload["model"] == "whisper-large-v3-turbo"
    assert payload["diarized"] is True
    assert payload["segments"][0]["speaker"] == "SPEAKER_01"
    assert payload["speaker_genders"]["SPEAKER_01"] == "female"


def test_transcribe_recovers_missing_speech_from_audible_gaps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 8.0s WAV with audible tone inside 1.5s-5.5s gap that VAD misses on pass 1
    sr = 16000
    t = np.linspace(0.0, 8.0, int(sr * 8.0), endpoint=False, dtype=np.float32)
    samples = np.zeros_like(t)
    gap_mask = (t >= 2.0) & (t <= 4.5)
    samples[gap_mask] = 0.25 * np.sin(2.0 * np.pi * 300.0 * t[gap_mask])
    pcm16 = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)

    wav_path = tmp_path / "gap_speech.wav"
    audio.write_pcm16_mono_wav(pcm16, wav_path, sample_rate=sr)

    calls: list[dict[str, object]] = []

    class FakeGapModel:
        def transcribe(
            self,
            audio_data: object,
            language: str | None = None,
            vad_filter: bool = True,
            beam_size: int = 5,
            word_timestamps: bool = False,
            vad_parameters: dict[str, object] | None = None,
            condition_on_previous_text: bool = True,
            no_speech_threshold: float = 0.6,
        ):
            calls.append(
                {
                    "vad_filter": vad_filter,
                    "vad_parameters": vad_parameters,
                    "word_timestamps": word_timestamps,
                    "condition_on_previous_text": condition_on_previous_text,
                    "no_speech_threshold": no_speech_threshold,
                    "len": len(audio_data) if isinstance(audio_data, np.ndarray) else 0,
                }
            )
            if vad_filter:
                # Primary pass misses the 1.2s-5.8s middle part
                segs = [
                    SimpleNamespace(start=0.1, end=1.2, text="Opening line."),
                    SimpleNamespace(start=5.8, end=7.5, text="Closing line."),
                ]
                info = SimpleNamespace(language="en", language_probability=0.95, duration=8.0)
                return iter(segs), info
            # Recovery pass on the trimmed speech-island slice returns real speech + hallucinations
            segs = [
                SimpleNamespace(start=0.2, end=1.2, text="Missed middle dialogue!"),
                SimpleNamespace(start=1.3, end=1.8, text="Thank you for watching."),
                SimpleNamespace(start=1.8, end=2.1, text="嗯", no_speech_prob=0.56, avg_logprob=-0.8),
            ]
            info = SimpleNamespace(language="en", language_probability=0.9, duration=2.0)
            return iter(segs), info

    from faster_whisper import vad as fw_vad

    monkeypatch.setattr(
        fw_vad,
        "get_speech_timestamps",
        lambda *_args, **_kw: [{"start": int(2.0 * sr), "end": int(4.5 * sr)}],
    )
    monkeypatch.setattr(transcribe, "_create_whisper_model", lambda **_kw: FakeGapModel())

    result = transcribe.transcribe_audio(wav_path, model_size="base")
    assert len(calls) == 2
    assert calls[0]["vad_filter"] is True
    assert calls[0]["condition_on_previous_text"] is False
    assert calls[0]["no_speech_threshold"] == 0.80
    assert isinstance(calls[0]["vad_parameters"], dict)
    assert calls[0]["vad_parameters"]["threshold"] == 0.24
    assert calls[1]["vad_filter"] is False
    assert calls[1]["word_timestamps"] is True

    # Recovered speech merged in chronological order, hallucinations & uncertain grunts dropped
    assert [s["text"] for s in result["segments"]] == [
        "Opening line.",
        "Missed middle dialogue!",
        "Closing line.",
    ]
    # Trimmed VAD window starts at 2.0 - 0.25 = 1.75s -> segment start 1.75 + 0.2 = 1.95s
    assert result["segments"][1]["start"] == 1.95
    assert result["segments"][1]["end"] == 2.95


def test_align_segments_to_speech_onset_snaps_leading_trailing_silence(tmp_path: Path) -> None:
    sr = 16000
    t = np.linspace(0.0, 5.0, int(sr * 5.0), endpoint=False, dtype=np.float32)
    samples = np.zeros_like(t)
    # Actual vocal bursts: 1.35s..2.10s and 3.00s..3.85s
    m1 = (t >= 1.35) & (t <= 2.10)
    m2 = (t >= 3.00) & (t <= 3.85)
    samples[m1] = 0.35 * np.sin(2.0 * np.pi * 240.0 * t[m1])
    samples[m2] = 0.35 * np.sin(2.0 * np.pi * 280.0 * t[m2])
    pcm16 = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)

    wav_path = tmp_path / "onset.wav"
    audio.write_pcm16_mono_wav(pcm16, wav_path, sample_rate=sr)

    # Seg 0 has 350ms leading + 400ms trailing dead silence; Seg 1 clipped 120ms of speech start
    raw_segments = [
        {"start": 1.00, "end": 2.50, "speaker": "SPEAKER_00", "text": "Line 1"},
        {"start": 3.12, "end": 3.70, "speaker": "SPEAKER_00", "text": "Line 2"},
    ]
    refined = transcribe.align_segments_to_speech_onset(raw_segments, wav_path, backend="local")
    assert 1.28 <= refined[0]["start"] <= 1.37
    assert 2.08 <= refined[0]["end"] <= 2.20
    # Seg 1 start pulled back to ~2.98s and clipped tail extended to ~3.88s
    assert 2.94 <= refined[1]["start"] <= 3.04
    assert 3.83 <= refined[1]["end"] <= 3.94
    assert refined[0]["end"] < refined[1]["start"]


def test_dedupe_hallucinated_repetitions_collapses_runs_and_ping_pong_loops() -> None:
    def seg(i: int, text: str) -> dict[str, object]:
        return {"start": float(i), "end": float(i) + 0.9, "speaker": "SPEAKER_00", "text": text}

    raw = [
        seg(0, "Wait!"),
        seg(1, "Wait!"),  # Legitimate short double exclamation -> keep both
        seg(2, "Put it on"),
        seg(3, "Put it on"),
        seg(4, "Put it on"),  # 3x run -> collapse to 1
        seg(5, "Line A"),
        seg(6, "Line B"),
        seg(7, "Line A"),
        seg(8, "Line B"),
        seg(9, "Line A"),
        seg(10, "Line B"),
        seg(11, "Line A"),  # Alternating ping-pong loop -> collapse to 1 cycle
        *[seg(12 + k, "Put it on") for k in range(10)],  # 10x run -> collapse to 1
        seg(22, "Final real line."),
    ]
    cleaned = transcribe.dedupe_hallucinated_repetitions(raw)
    assert [s["text"] for s in cleaned] == [
        "Wait!",
        "Wait!",
        "Put it on",
        "Line A",
        "Line B",
        "Put it on",
        "Final real line.",
    ]

    # Intra-segment 4x+ phrase loop also collapses cleanly
    looped = [seg(0, "Hello there Hello there Hello there Hello there")]
    assert transcribe.dedupe_hallucinated_repetitions(looped)[0]["text"] == "Hello there"


def test_normalize_segments_drops_high_no_speech_and_compressed_hallucinations() -> None:
    raw = [
        {"start": 0.0, "end": 1.2, "text": "Real line.", "no_speech_prob": 0.1, "avg_logprob": -0.3},
        {"start": 1.3, "end": 2.5, "text": "Ghost loop.", "no_speech_prob": 0.95, "avg_logprob": -0.5},
        {"start": 2.6, "end": 3.8, "text": "Low conf.", "no_speech_prob": 0.85, "avg_logprob": -1.1},
        {"start": 3.9, "end": 5.0, "text": "Compressed.", "compression_ratio": 3.2},
    ]
    out = transcribe._normalize_segments(raw, duration=6.0, speaker_label="SPEAKER_00")
    assert [s["text"] for s in out] == ["Real line."]


def test_extract_whisper_clamps_dtw_stretched_first_word_and_tightens_oversized_segment(
    tmp_path: Path,
) -> None:
    # 1. Word-level DTW stretch: first character spans 15s of dead air before actual speech.
    fake_seg = SimpleNamespace(
        start=10.0,
        end=26.5,
        text="只要你先生不在",
        words=[
            SimpleNamespace(start=10.0, end=25.1, word="只"),
            SimpleNamespace(start=25.1, end=26.5, word="要你先生不在"),
        ],
    )
    extracted = transcribe._extract_whisper_segments([fake_seg], duration=30.0, speaker_label="SPEAKER_00")
    assert len(extracted) == 1
    assert extracted[0]["start"] >= 23.0
    assert extracted[0]["end"] == 26.5

    # 2. Segment-level stretch (no word timestamps): 2-char phrase stretched over 18s of silence.
    sr = 16000
    t = np.linspace(0.0, 22.0, int(sr * 22.0), endpoint=False, dtype=np.float32)
    samples = np.zeros_like(t)
    burst = (t >= 18.8) & (t <= 19.8)
    samples[burst] = 0.4 * np.sin(2.0 * np.pi * 240.0 * t[burst])
    wav_path = tmp_path / "stretched.wav"
    audio.write_pcm16_mono_wav(
        np.clip(samples * 32767.0, -32768, 32767).astype(np.int16),
        wav_path,
        sample_rate=sr,
    )
    raw_segments = [
        {"start": 2.0, "end": 20.0, "speaker": "SPEAKER_00", "text": "不要"},
    ]
    refined = transcribe.align_segments_to_speech_onset(raw_segments, wav_path, backend="local")
    assert refined[0]["start"] >= 17.5
    assert refined[0]["end"] <= 20.05


def test_pass1_preserves_bgm_dialogue_windows_and_gap_filter_blocks_singing_and_loops() -> None:
    # Dramatic dialogue over loud BGM routinely hits nsp 0.83-0.89 with solid logprob;
    # Pass 1 must keep these instead of wiping out an entire 30s Whisper window.
    assert transcribe._is_low_confidence_hallucination(0.83, -0.93, 1.21) is False
    assert transcribe._is_low_confidence_hallucination(0.89, -0.46, 0.86) is False
    # True low-confidence / silence / loop ghosts are still dropped.
    assert transcribe._is_low_confidence_hallucination(0.85, -1.10, 1.10) is True
    assert transcribe._is_low_confidence_hallucination(0.95, -0.50, 1.00) is True
    assert transcribe._is_low_confidence_hallucination(0.20, -0.60, 2.80) is True

    # Gap-recovery filter accepts genuine missed dialogue and blocks singing/grunts/phrases.
    assert transcribe._is_low_confidence_gap_segment("能记下你昨天的物理笔记吗", 0.10, -0.26, 0.90) is False
    assert transcribe._is_low_confidence_gap_segment("名辰宇 19岁 体魄8", 0.85, -0.41, 0.86) is False
    assert transcribe._is_low_confidence_gap_segment("我才是你的女人", 0.04, -1.08, 1.00) is False
    assert transcribe._is_low_confidence_gap_segment("我只要自行做就好", 0.21, -1.41, 0.69) is True
    assert transcribe._is_low_confidence_gap_segment("嗯", 0.56, -0.77, 0.80) is True
    assert transcribe._is_low_confidence_gap_segment("字幕by索兰娅", 0.10, -0.40, 0.90) is True
    assert transcribe._is_low_confidence_gap_segment("好,我們下次再見", 0.38, -0.90, 0.90) is True


def test_gap_recovery_discards_bgm_repetition_loops_and_overlapping_duplicates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sr = 16000
    audio_input = np.zeros(sr * 12, dtype=np.float32)

    monkeypatch.setattr(
        transcribe,
        "_find_vad_speech_recovery_windows",
        lambda **_kw: [(2.0, 6.0), (7.0, 10.5)],
    )

    class FakeLoopModel:
        def __init__(self) -> None:
            self.idx = 0

        def transcribe(self, _audio: object, **_kw: object):
            self.idx += 1
            if self.idx == 1:
                # BGM chant loop: 4x identical phrase -> whole slice discarded
                segs = [
                    SimpleNamespace(start=0.1, end=0.9, text="把他家里带走", no_speech_prob=0.2, avg_logprob=-0.8),
                    SimpleNamespace(start=1.0, end=1.8, text="把他家里带走", no_speech_prob=0.2, avg_logprob=-0.8),
                    SimpleNamespace(start=1.9, end=2.7, text="把他家里带走", no_speech_prob=0.2, avg_logprob=-0.8),
                    SimpleNamespace(start=2.8, end=3.6, text="把他家里带走", no_speech_prob=0.2, avg_logprob=-0.8),
                ]
            else:
                # Real line + duplicate overlapping an existing Pass-1 segment at 10.2-11.5
                segs = [
                    SimpleNamespace(start=0.2, end=1.8, text="真是不知所措", no_speech_prob=0.1, avg_logprob=-0.5),
                    SimpleNamespace(start=3.1, end=3.5, text="Already covered", no_speech_prob=0.1, avg_logprob=-0.5),
                ]
            return iter(segs), SimpleNamespace(language="zh", language_probability=0.95, duration=3.5)

    existing = [
        {"start": 0.2, "end": 1.6, "speaker": "SPEAKER_00", "text": "Opening"},
        {"start": 10.1, "end": 11.5, "speaker": "SPEAKER_00", "text": "Already covered"},
    ]
    merged = transcribe._recover_missing_speech_gaps(
        FakeLoopModel(), audio_input, existing, 12.0, "zh", "SPEAKER_00"
    )
    assert [s["text"] for s in merged] == ["Opening", "真是不知所措", "Already covered"]
    assert merged[1]["start"] == 7.2
    assert merged[1]["end"] == 8.8
