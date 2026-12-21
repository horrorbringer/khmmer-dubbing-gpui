"""Audio extraction, conversion, and timeline assembly helpers backed by FFmpeg."""

from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np


def _require_ffmpeg() -> None:
    """Ensure ffmpeg is available on PATH."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "FFmpeg executable not found on PATH. Install FFmpeg and retry."
        )


def run_ffmpeg(cmd: list[str], action_label: str) -> None:
    """Execute an FFmpeg command and raise a readable error on failure."""
    _require_ffmpeg()
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        stderr_tail = "\n".join(result.stderr.strip().splitlines()[-10:])
        raise RuntimeError(
            f"FFmpeg failed {action_label} (exit code {result.returncode}):\n{stderr_tail}"
        )


_run_ffmpeg = run_ffmpeg


def build_extract_audio_cmd(
    video_path: Path,
    output_wav_path: Path,
    sample_rate: int = 16000,
) -> list[str]:
    """Build the FFmpeg command to extract mono 16-bit PCM WAV audio."""
    return [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-af",
        "aresample=async=1:first_pts=0",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        str(output_wav_path),
    ]


def extract_audio(
    video_path: Path,
    output_wav_path: Path,
    sample_rate: int = 16000,
) -> Path:
    """Extract mono PCM WAV audio from a video file using FFmpeg."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Input video not found: {video_path}")

    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_extract_audio_cmd(video_path, output_wav_path, sample_rate=sample_rate)
    _run_ffmpeg(cmd, f"extracting audio from '{video_path.name}'")

    if not output_wav_path.is_file() or output_wav_path.stat().st_size == 0:
        raise RuntimeError(
            f"FFmpeg finished without producing a valid audio file at: {output_wav_path}"
        )

    return output_wav_path


def _build_atempo_filter(tempo: float) -> str:
    """Build a valid FFmpeg atempo filter chain (each stage in [0.5, 2.0])."""
    if tempo <= 0:
        raise ValueError(f"Tempo must be positive, got {tempo}.")
    factors: list[float] = []
    remaining = float(tempo)
    while remaining > 2.0:
        factors.append(2.0)
        remaining /= 2.0
    while remaining < 0.5:
        factors.append(0.5)
        remaining /= 0.5
    factors.append(remaining)
    return ",".join(f"atempo={factor:.4f}" for factor in factors)


def convert_to_wav(
    input_audio_path: Path,
    output_wav_path: Path,
    sample_rate: int = 24000,
    tempo: float = 1.0,
) -> Path:
    """Convert any audio file into standardized mono 16-bit PCM WAV."""
    if not input_audio_path.is_file():
        raise FileNotFoundError(f"Input audio file not found: {input_audio_path}")

    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_audio_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
    ]
    if abs(tempo - 1.0) > 1e-3:
        cmd.extend(["-filter:a", _build_atempo_filter(tempo)])
    cmd.append(str(output_wav_path))

    _run_ffmpeg(cmd, f"converting '{input_audio_path.name}' to WAV")
    return output_wav_path


def get_wav_duration(wav_path: Path) -> float:
    """Return the duration in seconds of a WAV file."""
    with wave.open(str(wav_path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
    return frames / float(rate) if rate > 0 else 0.0


def trim_wav_silence(
    wav_path: Path,
    threshold_db: float = -48.0,
    pad_ms: float = 25.0,
) -> Path:
    """Trim leading and trailing digital silence from a mono 16-bit PCM WAV."""
    with wave.open(str(wav_path), "rb") as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2:
            return wav_path
        sample_rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    arr = np.frombuffer(raw, dtype=np.int16)
    if arr.size == 0 or sample_rate <= 0:
        return wav_path

    amp_threshold = max(1, int(round(32767.0 * (10.0 ** (threshold_db / 20.0)))))
    active = np.flatnonzero(np.abs(arr.astype(np.int32)) >= amp_threshold)
    if active.size == 0:
        return wav_path

    pad_samples = max(0, int(round((pad_ms / 1000.0) * sample_rate)))
    start = max(0, int(active[0]) - pad_samples)
    end = min(int(arr.size), int(active[-1]) + 1 + pad_samples)
    if start == 0 and end == arr.size:
        return wav_path

    # Apply a tiny 4 ms raised-cosine ramp so trimmed segment previews never pop.
    micro_fade = max(0, int(round(0.004 * sample_rate)))
    trimmed = _apply_edge_fades(arr[start:end], micro_fade)
    return write_pcm16_mono_wav(trimmed, wav_path, sample_rate=sample_rate)


def load_pcm16_mono_wav(audio_path: Path, expected_rate: int = 16000) -> np.ndarray:
    """Read a mono 16-bit PCM WAV file into a float32 array in [-1.0, 1.0]."""
    with wave.open(str(audio_path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        if channels != 1 or sampwidth != 2 or framerate != expected_rate:
            raise ValueError(
                f"Expected {expected_rate} Hz mono 16-bit PCM WAV, got "
                f"{framerate} Hz, {channels} channel(s), {sampwidth * 8}-bit."
            )
        raw_frames = wf.readframes(wf.getnframes())

    return np.frombuffer(raw_frames, dtype=np.int16).astype(np.float32) / 32768.0


def write_pcm16_mono_wav(
    samples: np.ndarray,
    output_wav_path: Path,
    sample_rate: int,
) -> Path:
    """Write a mono int16 or float32 NumPy waveform to a 16-bit PCM WAV file."""
    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    if np.issubdtype(samples.dtype, np.floating):
        pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    else:
        pcm = samples.astype(np.int16, copy=False)

    with wave.open(str(output_wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return output_wav_path


def _remove_dc_offset(samples: np.ndarray) -> np.ndarray:
    """Remove residual DC bias from speech waveforms without touching pure-DC test signals."""
    if samples.size < 16:
        return samples
    f = samples.astype(np.float32, copy=False)
    mean = float(np.mean(f))
    std = float(np.std(f))
    if std > 1e-4 and abs(mean) > 1.0 and abs(mean) < 0.5 * std:
        return np.clip(np.rint(f - mean), -32768, 32767).astype(np.int16)
    return samples


def _apply_edge_fades(samples: np.ndarray, fade_samples: int) -> np.ndarray:
    """Apply smooth raised-cosine (half-Hann) fade-in/out ramps to prevent boundary clicks."""
    if fade_samples <= 0 or samples.size < 4:
        return samples
    ramp_len = min(fade_samples, samples.size // 4)
    if ramp_len <= 0:
        return samples

    faded = _remove_dc_offset(samples).astype(np.float32, copy=True)
    # Raised-cosine S-curve has zero slope at both ends for click-free edges.
    t = np.linspace(0.0, np.pi, ramp_len, endpoint=True, dtype=np.float32)
    ramp = 0.5 * (1.0 - np.cos(t))
    faded[:ramp_len] *= ramp
    faded[-ramp_len:] *= ramp[::-1]
    return np.clip(np.rint(faded), -32768, 32767).astype(np.int16)


def assemble_timeline_wav(
    segment_entries: list[tuple[float, Path]],
    output_wav_path: Path,
    total_duration: float = 0.0,
    sample_rate: int = 24000,
    fade_ms: float = 15.0,
) -> Path:
    """Place standardized mono PCM WAV segments onto a single silent timeline.

    Uses raised-cosine edge fades and float32 additive blending (with a brief
    micro-crossfade on colliding/back-to-back segments) so dubbed speech never
    clicks, pops, or hard-clips between lines.
    """
    placed: list[tuple[int, np.ndarray]] = []
    cursor_sample = 0
    max_end_sample = max(0, int(round(total_duration * sample_rate)))
    fade_samples = max(0, int(round((fade_ms / 1000.0) * sample_rate)))
    crossfade_samples = fade_samples // 2

    for start_sec, seg_path in segment_entries:
        with wave.open(str(seg_path), "rb") as wf:
            if (
                wf.getnchannels() != 1
                or wf.getsampwidth() != 2
                or wf.getframerate() != sample_rate
            ):
                raise ValueError(
                    f"Segment '{seg_path.name}' must be {sample_rate} Hz mono 16-bit PCM."
                )
            raw = wf.readframes(wf.getnframes())
        arr = _apply_edge_fades(np.frombuffer(raw, dtype=np.int16), fade_samples)
        desired_start = max(0, int(round(start_sec * sample_rate)))
        if cursor_sample > 0 and desired_start <= cursor_sample:
            # Blend colliding/back-to-back lines smoothly over a brief micro-crossfade.
            overlap = min(crossfade_samples, cursor_sample, len(arr) // 4)
            start_sample = max(0, cursor_sample - overlap)
        else:
            start_sample = desired_start
        end_sample = start_sample + len(arr)
        placed.append((start_sample, arr))
        cursor_sample = end_sample
        if end_sample > max_end_sample:
            max_end_sample = end_sample

    timeline = np.zeros(max_end_sample, dtype=np.float32)
    for start_sample, arr in placed:
        timeline[start_sample : start_sample + len(arr)] += arr.astype(np.float32)

    pcm = np.clip(np.rint(timeline), -32768, 32767).astype(np.int16)
    return write_pcm16_mono_wav(pcm, output_wav_path, sample_rate=sample_rate)
