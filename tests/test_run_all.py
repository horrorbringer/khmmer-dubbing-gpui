"""Tests for the end-to-end M1-M4 orchestrator (pipeline.run_all)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pipeline import run_all


def test_run_pipeline_emits_progress_json_and_calls_m1_to_m4(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    video = tmp_path / "input.mp4"
    video.write_bytes(b"video")
    out_video = tmp_path / "dubbed.mp4"

    calls: list[str] = []

    def fake_m1(video_path: Path, output_path: Path, **_kwargs: object) -> Path:
        calls.append("m1")
        output_path.write_text("{}", encoding="utf-8")
        return output_path

    def fake_m2(transcript_path: Path, output_path: Path, **_kwargs: object) -> Path:
        calls.append("m2")
        assert transcript_path.is_file()
        output_path.write_text("{}", encoding="utf-8")
        return output_path

    def fake_m3(translated_path: Path, output_wav_path: Path, **_kwargs: object) -> list[dict[str, object]]:
        calls.append("m3")
        assert translated_path.is_file()
        output_wav_path.write_bytes(b"WAV")
        return [{"status": "ok", "output_wav": str(output_wav_path)}]

    def fake_m4(video_path: Path, dubbed_audio_path: Path, output_path: Path, **_kwargs: object) -> Path:
        calls.append("m4")
        assert video_path == video.resolve()
        assert dubbed_audio_path.is_file()
        output_path.write_bytes(b"MP4")
        return output_path

    monkeypatch.setattr(run_all, "run_m1", fake_m1)
    monkeypatch.setattr(run_all, "run_m2", fake_m2)
    monkeypatch.setattr(run_all, "run_m3", fake_m3)
    monkeypatch.setattr(run_all, "run_m4", fake_m4)
    monkeypatch.setattr(
        run_all,
        "collect_render_qc",
        lambda **_kwargs: {"status": "pass", "summary": "stub", "checks": []},
    )

    code = run_all.main([str(video), "-o", str(out_video), "--progress-json"])
    assert code == 0
    assert calls == ["m1", "m2", "m3", "m4"]
    assert out_video.is_file()

    events = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert [e["event"] for e in events] == ["stage", "stage", "stage", "stage", "done"]
    assert events[-1]["output_video"] == str(out_video.resolve())
    assert events[-1]["qc"]["status"] == "pass"


def test_run_pipeline_missing_video(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = run_all.main([str(tmp_path / "nope.mp4")])
    assert code == 1
    assert "Input video not found" in capsys.readouterr().err


def test_run_pipeline_transcribe_only_mode_skips_m2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    video = tmp_path / "input.mp4"
    video.write_bytes(b"video")
    out_json = tmp_path / "script_only.json"
    calls: list[str] = []

    def fake_m1(video_path: Path, output_path: Path, **_kwargs: object) -> Path:
        calls.append("m1")
        output_path.write_text(
            json.dumps(
                {
                    "language": "zh",
                    "duration": 3.5,
                    "diarized": True,
                    "speaker_genders": {"SPEAKER_00": "male"},
                    "segments": [
                        {
                            "start": 0.2,
                            "end": 1.6,
                            "speaker": "SPEAKER_00",
                            "text": "你好世界",
                        }
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return output_path

    def fail_m2(*_args: object, **_kwargs: object) -> Path:
        raise AssertionError("M2 translate must NOT run in transcribe-only mode")

    monkeypatch.setattr(run_all, "run_m1", fake_m1)
    monkeypatch.setattr(run_all, "run_m2", fail_m2)

    code = run_all.main(
        [
            str(video),
            "--mode",
            "transcribe",
            "--translated-json",
            str(out_json),
            "--progress-json",
        ]
    )
    assert code == 0
    assert calls == ["m1"]
    assert out_json.is_file()

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["source_language"] == "zh"
    assert payload["segments"] == [
        {
            "start": 0.2,
            "end": 1.6,
            "speaker": "SPEAKER_00",
            "source_text": "你好世界",
            "km_text": "",
        }
    ]
    events = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert [e["event"] for e in events] == ["stage", "prepared"]
    assert events[-1]["segments"][0]["source_text"] == "你好世界"
    assert events[-1]["segments"][0]["km_text"] == ""


def test_run_pipeline_prepare_and_render_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    video = tmp_path / "input.mp4"
    video.write_bytes(b"video")
    translated_json = tmp_path / "edited_km.json"
    out_video = tmp_path / "final.mp4"

    def fake_m1(video_path: Path, output_path: Path, **_kwargs: object) -> Path:
        output_path.write_text('{"segments":[]}', encoding="utf-8")
        return output_path

    def fake_m2(transcript_path: Path, output_path: Path, **_kwargs: object) -> Path:
        output_path.write_text(
            json.dumps(
                {
                    "duration": 2.0,
                    "segments": [
                        {
                            "start": 0.0,
                            "end": 2.0,
                            "speaker": "SPEAKER_00",
                            "source_text": "Hi",
                            "km_text": "សួស្តី",
                        }
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return output_path

    monkeypatch.setattr(run_all, "run_m1", fake_m1)
    monkeypatch.setattr(run_all, "run_m2", fake_m2)

    assert (
        run_all.main(
            [
                str(video),
                "--mode",
                "prepare",
                "--translated-json",
                str(translated_json),
                "--progress-json",
            ]
        )
        == 0
    )
    prep_events = [
        json.loads(line) for line in capsys.readouterr().out.strip().splitlines()
    ]
    assert prep_events[-1]["event"] == "prepared"
    assert prep_events[-1]["segments"][0]["km_text"] == "សួស្តី"

    captured_voices: dict[str, str] | None = None

    def fake_m3(
        translated_path: Path,
        output_wav_path: Path,
        speaker_voices: dict[str, str] | None = None,
        **_kwargs: object,
    ) -> list[dict[str, object]]:
        nonlocal captured_voices
        captured_voices = speaker_voices
        output_wav_path.write_bytes(b"WAV")
        return [{"status": "ok", "output_wav": str(output_wav_path)}]

    def fake_m4(
        video_path: Path,
        dubbed_audio_path: Path,
        output_path: Path,
        subtitle_path: Path | None = None,
        burn_subtitles: bool = False,
        **_kwargs: object,
    ) -> Path:
        assert subtitle_path is not None and subtitle_path.is_file()
        assert burn_subtitles is True
        output_path.write_bytes(b"MP4")
        return output_path

    monkeypatch.setattr(run_all, "run_m3", fake_m3)
    monkeypatch.setattr(run_all, "run_m4", fake_m4)
    monkeypatch.setattr(
        run_all,
        "collect_render_qc",
        lambda **_kwargs: {"status": "pass", "summary": "stub", "checks": []},
    )

    assert (
        run_all.main(
            [
                str(video),
                "-o",
                str(out_video),
                "--mode",
                "render",
                "--translated-json",
                str(translated_json),
                "--speaker-voices",
                '{"SPEAKER_00":"km-KH-PisethNeural"}',
                "--export-subtitles",
                "srt",
                "--dual-subtitles",
                "--burn-subtitles",
                "--progress-json",
            ]
        )
        == 0
    )
    assert captured_voices == {"SPEAKER_00": "km-KH-PisethNeural"}
    expected_srt = out_video.with_suffix(".srt")
    assert expected_srt.is_file()
    assert "សួស្តី\nHi" in expected_srt.read_text(encoding="utf-8")
    render_events = [
        json.loads(line) for line in capsys.readouterr().out.strip().splitlines()
    ]
    assert [e["event"] for e in render_events] == ["stage", "stage", "done"]
    assert render_events[-1]["output_video"] == str(out_video.resolve())
    assert render_events[-1]["subtitles_path"] == str(expected_srt.resolve())


def test_run_pipeline_remove_vocals_passes_bg_audio_to_m4(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "input.mp4"
    video.write_bytes(b"video")
    translated_json = tmp_path / "edited_km.json"
    translated_json.write_text(
        json.dumps(
            {
                "duration": 2.0,
                "segments": [
                    {
                        "start": 0.0,
                        "end": 2.0,
                        "speaker": "SPEAKER_00",
                        "source_text": "Hi",
                        "km_text": "សួស្តី",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    out_video = tmp_path / "final_inst.mp4"
    captured: dict[str, object] = {}

    def fake_m3(
        translated_path: Path, output_wav_path: Path, **_kwargs: object
    ) -> list[dict[str, object]]:
        output_wav_path.write_bytes(b"WAV")
        return [{"status": "ok", "output_wav": str(output_wav_path)}]

    def fake_extract_instrumental(
        video_path: Path, output_wav_path: Path, **_kwargs: object
    ) -> Path:
        captured["separated_video"] = video_path
        output_wav_path.write_bytes(b"INST")
        return output_wav_path

    def fake_m4(
        video_path: Path,
        dubbed_audio_path: Path,
        output_path: Path,
        bg_audio_path: Path | None = None,
        **_kwargs: object,
    ) -> Path:
        captured["bg_audio_path"] = bg_audio_path
        output_path.write_bytes(b"MP4")
        return output_path

    monkeypatch.setattr(run_all, "has_audio_stream", lambda _p: True)
    monkeypatch.setattr(run_all, "run_m3", fake_m3)
    monkeypatch.setattr(
        run_all, "extract_instrumental_from_video", fake_extract_instrumental
    )
    monkeypatch.setattr(run_all, "run_m4", fake_m4)
    monkeypatch.setattr(
        run_all,
        "collect_render_qc",
        lambda **_kwargs: {"status": "pass", "summary": "stub", "checks": []},
    )

    code = run_all.main(
        [
            str(video),
            "-o",
            str(out_video),
            "--mode",
            "render",
            "--translated-json",
            str(translated_json),
            "--bg-volume",
            "0.25",
            "--remove-vocals",
        ]
    )
    assert code == 0
    assert captured["separated_video"] == video.resolve()
    assert captured["bg_audio_path"] is not None


def test_run_pipeline_caches_stage1_transcript_when_stage2_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "cached_ep.mp4"
    video.write_bytes(b"video-bytes")
    out_json = tmp_path / "translated.json"

    m1_calls = 0

    def fake_m1(video_path: Path, output_path: Path, **_kwargs: object) -> Path:
        nonlocal m1_calls
        m1_calls += 1
        output_path.write_text(
            json.dumps(
                {
                    "language": "zh",
                    "duration": 2.0,
                    "segments": [
                        {
                            "start": 0.0,
                            "end": 1.5,
                            "speaker": "SPEAKER_00",
                            "text": "你好",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        return output_path

    def flaky_m2(transcript_path: Path, output_path: Path, **_kwargs: object) -> Path:
        raise RuntimeError("Gemini LLM error (503): high demand")

    monkeypatch.setattr(run_all, "run_m1", fake_m1)
    monkeypatch.setattr(run_all, "run_m2", flaky_m2)

    assert (
        run_all.main(
            [str(video), "--mode", "prepare", "--translated-json", str(out_json)]
        )
        == 1
    )
    assert m1_calls == 1

    def ok_m2(transcript_path: Path, output_path: Path, **_kwargs: object) -> Path:
        data = json.loads(transcript_path.read_text(encoding="utf-8"))
        assert data["segments"][0]["text"] == "你好"
        output_path.write_text(
            json.dumps(
                {
                    "duration": 2.0,
                    "segments": [
                        {
                            "start": 0.0,
                            "end": 1.5,
                            "speaker": "SPEAKER_00",
                            "source_text": "你好",
                            "km_text": "សួស្តី",
                        }
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return output_path

    monkeypatch.setattr(run_all, "run_m2", ok_m2)
    assert (
        run_all.main(
            [str(video), "--mode", "prepare", "--translated-json", str(out_json)]
        )
        == 0
    )
    assert m1_calls == 1
    assert out_json.is_file()


def test_run_pipeline_forwards_asr_backend_and_isolates_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "cloud_ep.mp4"
    video.write_bytes(b"video-bytes")
    out_json = tmp_path / "translated.json"

    captured_m1_calls: list[dict[str, object]] = []

    def fake_m1(video_path: Path, output_path: Path, **kwargs: object) -> Path:
        captured_m1_calls.append(kwargs)
        output_path.write_text(
            json.dumps(
                {
                    "language": "en",
                    "duration": 1.5,
                    "backend": kwargs.get("asr_backend"),
                    "model": kwargs.get("model_size"),
                    "segments": [
                        {
                            "start": 0.0,
                            "end": 1.5,
                            "speaker": "SPEAKER_00",
                            "text": "Hello cloud",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        return output_path

    def fake_m2(transcript_path: Path, output_path: Path, **_kwargs: object) -> Path:
        output_path.write_text(
            json.dumps(
                {
                    "duration": 1.5,
                    "segments": [
                        {
                            "start": 0.0,
                            "end": 1.5,
                            "speaker": "SPEAKER_00",
                            "source_text": "Hello cloud",
                            "km_text": "សួស្តី",
                        }
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return output_path

    monkeypatch.setattr(run_all, "run_m1", fake_m1)
    monkeypatch.setattr(run_all, "run_m2", fake_m2)

    local_cache = run_all._get_asr_cache_path(
        video.resolve(), None, None, False, None, asr_backend="local"
    )
    groq_cache = run_all._get_asr_cache_path(
        video.resolve(), None, None, False, None, asr_backend="groq"
    )
    assert local_cache != groq_cache

    code = run_all.main(
        [
            str(video),
            "--mode",
            "prepare",
            "--translated-json",
            str(out_json),
            "--asr-backend",
            "groq",
            "--asr-base-url",
            "https://proxy.example/v1",
        ]
    )
    assert code == 0
    assert len(captured_m1_calls) == 1
    assert captured_m1_calls[0]["asr_backend"] == "groq"
    assert captured_m1_calls[0]["model_size"] == "whisper-large-v3-turbo"
    assert captured_m1_calls[0]["asr_base_url"] == "https://proxy.example/v1"


def test_no_asr_cache_forces_fresh_retranscription(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "retrans.mp4"
    video.write_bytes(b"video-bytes")
    out_json = tmp_path / "retrans.json"
    m1_calls = 0

    def fake_m1(video_path: Path, output_path: Path, **_kwargs: object) -> Path:
        nonlocal m1_calls
        m1_calls += 1
        output_path.write_text(
            json.dumps(
                {
                    "language": "zh",
                    "duration": 2.0,
                    "segments": [
                        {
                            "start": 0.0,
                            "end": 1.0,
                            "speaker": "SPEAKER_00",
                            "text": f"pass-{m1_calls}",
                        }
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return output_path

    monkeypatch.setattr(run_all, "run_m1", fake_m1)

    # Pass 1: populates cache
    assert run_all.main([str(video), "--mode", "transcribe", "--translated-json", str(out_json)]) == 0
    assert m1_calls == 1
    assert json.loads(out_json.read_text(encoding="utf-8"))["segments"][0]["source_text"] == "pass-1"

    # Pass 2 without --no-asr-cache: reuses cache
    assert run_all.main([str(video), "--mode", "transcribe", "--translated-json", str(out_json)]) == 0
    assert m1_calls == 1

    # Pass 3 with --no-asr-cache: bypasses cache and runs fresh M1
    assert (
        run_all.main(
            [
                str(video),
                "--mode",
                "transcribe",
                "--translated-json",
                str(out_json),
                "--no-asr-cache",
            ]
        )
        == 0
    )
    assert m1_calls == 2
    assert json.loads(out_json.read_text(encoding="utf-8"))["segments"][0]["source_text"] == "pass-2"

    # Cache key also differentiates remove_vocals
    c_raw = run_all._get_asr_cache_path(video.resolve(), None, None, False, None, remove_vocals=False)
    c_voc = run_all._get_asr_cache_path(video.resolve(), None, None, False, None, remove_vocals=True)
    assert c_raw != c_voc
