"""Tests for GPU/CUDA device resolution and Whisper CUDA->CPU fallback."""

from __future__ import annotations

import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from pipeline import device, transcribe


def test_resolve_ctranslate2_device_cpu_when_no_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("KHMER_DUBBING_DEVICE", raising=False)
    monkeypatch.setattr(device, "get_ctranslate2_cuda_count", lambda: 0)
    monkeypatch.setattr(device, "is_torch_cuda_available", lambda: False)

    assert device.resolve_ctranslate2_device() == ("cpu", "int8")


def test_resolve_ctranslate2_device_cuda_when_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("KHMER_DUBBING_DEVICE", raising=False)
    monkeypatch.setattr(device, "get_ctranslate2_cuda_count", lambda: 1)
    monkeypatch.setattr(
        device,
        "get_ctranslate2_supported_compute_types",
        lambda _dev: {"float16", "float32"},
    )

    assert device.resolve_ctranslate2_device() == ("cuda", "float16")


def test_resolve_ctranslate2_device_cuda_falls_back_from_unsupported_float16(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("KHMER_DUBBING_DEVICE", raising=False)
    monkeypatch.setattr(device, "get_ctranslate2_cuda_count", lambda: 1)
    monkeypatch.setattr(
        device,
        "get_ctranslate2_supported_compute_types",
        lambda _dev: {"float32"},
    )

    assert device.resolve_ctranslate2_device() == ("cuda", "float32")


def test_resolve_device_respects_env_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("KHMER_DUBBING_DEVICE", "cpu")
    monkeypatch.setattr(device, "get_ctranslate2_cuda_count", lambda: 1)
    monkeypatch.setattr(device, "is_torch_cuda_available", lambda: True)

    assert device.resolve_ctranslate2_device() == ("cpu", "int8")
    assert device.resolve_torch_device() == "cpu"


def test_transcribe_cuda_runtime_error_falls_back_to_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wav_path = tmp_path / "audio.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 1600)

    seen_calls: list[tuple[str, str]] = []
    fake_segments = [SimpleNamespace(start=0.0, end=1.0, text="Recovered on CPU")]
    fake_info = SimpleNamespace(language="en", language_probability=0.95, duration=1.2)

    class FakeModel:
        def __init__(self, dev: str) -> None:
            self.dev = dev

        def transcribe(self, _audio: object, **_kwargs: object):
            if self.dev == "cuda":
                raise RuntimeError("cublas64_12.dll not found")
            return iter(fake_segments), fake_info

    def fake_create(model_size: str, device: str, compute_type: str):
        seen_calls.append((device, compute_type))
        return FakeModel(device)

    monkeypatch.setattr(transcribe, "resolve_ctranslate2_device", lambda _d, _c: ("cuda", "float16"))
    monkeypatch.setattr(transcribe, "_create_whisper_model", fake_create)

    result = transcribe.transcribe_audio(wav_path, model_size="base")
    assert seen_calls == [("cuda", "float16"), ("cpu", "int8")]
    assert result["segments"][0]["text"] == "Recovered on CPU"


def test_transcribe_cuda_init_error_falls_back_to_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wav_path = tmp_path / "audio.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 1600)

    seen_calls: list[tuple[str, str]] = []
    fake_segments = [SimpleNamespace(start=0.0, end=1.0, text="Init fallback on CPU")]
    fake_info = SimpleNamespace(language="en", language_probability=0.95, duration=1.2)

    class FakeModel:
        def transcribe(self, _audio: object, **_kwargs: object):
            return iter(fake_segments), fake_info

    def fake_create(model_size: str, device: str, compute_type: str):
        seen_calls.append((device, compute_type))
        if device == "cuda":
            raise ValueError(
                "Requested float16 compute type, but the target device or backend "
                "do not support efficient float16 computation."
            )
        return FakeModel()

    monkeypatch.setattr(transcribe, "resolve_ctranslate2_device", lambda _d, _c: ("cuda", "float16"))
    monkeypatch.setattr(transcribe, "_create_whisper_model", fake_create)

    result = transcribe.transcribe_audio(wav_path, model_size="base")
    assert seen_calls == [("cuda", "float16"), ("cpu", "int8")]
    assert result["segments"][0]["text"] == "Init fallback on CPU"


def test_get_ctranslate2_cuda_count_returns_zero_when_cublas_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    from types import SimpleNamespace

    fake_ct2 = SimpleNamespace(get_cuda_device_count=lambda: 1)
    monkeypatch.setitem(sys.modules, "ctranslate2", fake_ct2)
    monkeypatch.setattr(device, "_has_windows_ct2_cuda_runtime", lambda: False)

    assert device.get_ctranslate2_cuda_count() == 0
