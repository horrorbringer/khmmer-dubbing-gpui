"""Tests for vocal removal / instrumental separation helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pipeline import audio, vocals


def test_separate_instrumental_writes_output_wav(tmp_path: Path) -> None:
    src_wav = tmp_path / "src.wav"
    out_wav = tmp_path / "inst.wav"
    model_dir = tmp_path / "models"
    audio.write_pcm16_mono_wav(
        np.full(16000, 120, dtype=np.int16), src_wav, sample_rate=16000
    )

    seen: dict[str, object] = {}

    class FakeSeparator:
        def __init__(self, **kwargs: object) -> None:
            seen["init"] = kwargs
            self.output_dir = Path(str(kwargs["output_dir"]))

        def load_model(self, model_filename: str = "") -> None:
            seen["model"] = model_filename

        def separate(
            self, audio_file_path: str, custom_output_names: dict[str, str] | None = None
        ) -> list[str]:
            seen["audio_file_path"] = audio_file_path
            seen["custom_output_names"] = custom_output_names
            produced = self.output_dir / "instrumental.wav"
            audio.write_pcm16_mono_wav(
                np.full(8000, 200, dtype=np.int16), produced, sample_rate=44100
            )
            return [produced.name]

    res = vocals.separate_instrumental(
        input_audio_path=src_wav,
        output_wav_path=out_wav,
        model_filename="UVR-MDX-NET-Inst_HQ_3.onnx",
        model_dir=model_dir,
        separator_cls=FakeSeparator,
    )
    assert res == out_wav
    assert out_wav.is_file() and out_wav.stat().st_size > 0
    assert seen["model"] == "UVR-MDX-NET-Inst_HQ_3.onnx"
    assert seen["init"]["output_single_stem"] == "Instrumental"


def test_separate_instrumental_missing_input(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        vocals.separate_instrumental(tmp_path / "nope.wav", tmp_path / "out.wav")


def test_configure_safe_separator_device_forces_cpu_when_cuda_unusable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeSep:
        def __init__(self) -> None:
            self.torch_device = "cuda:0"
            self.torch_device_cpu = "cpu"
            self.onnx_execution_provider = ["CUDAExecutionProvider"]

    monkeypatch.setattr(vocals, "resolve_torch_device", lambda: "cpu")
    sep = FakeSep()
    vocals._configure_safe_separator_device(sep)
    assert str(sep.torch_device) == "cpu"
    assert sep.onnx_execution_provider == ["CPUExecutionProvider"]

    # When CUDA is actually usable, leave separator's GPU config untouched.
    monkeypatch.setattr(vocals, "resolve_torch_device", lambda: "cuda")
    sep_gpu = FakeSep()
    vocals._configure_safe_separator_device(sep_gpu)
    assert sep_gpu.torch_device == "cuda:0"
    assert sep_gpu.onnx_execution_provider == ["CUDAExecutionProvider"]
