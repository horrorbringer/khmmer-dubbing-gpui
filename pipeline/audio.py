"""Audio extraction, conversion, and timeline assembly helpers backed by FFmpeg."""

from __future__ import annotations

from functools import lru_cache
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


@lru_cache(maxsize=1)
def _has_rubberband_filter() -> bool:
    """Return True if the system FFmpeg build includes librubberband for formant-preserving stretch."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return False
    try:
        proc = subprocess.run(
            [ffmpeg, "-hide_banner", "-filters"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return proc.returncode == 0 and " rubberband " in proc.stdout
    except Exception:
        return False


def _build_tempo_filter(tempo: float) -> str:
    """Build clean time-domain WSOLA tempo filter for speech.

    FFmpeg's ``atempo`` (WSOLA) avoids the hollow/metallic phase-vocoder ringing
    that ``librubberband`` introduces on 24 kHz mono MP3-decoded neural TTS.
    """
    return _build_atempo_filter(tempo)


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
        cmd.extend(["-filter:a", _build_tempo_filter(tempo)])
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
    threshold_db: float = -52.0,
    pad_ms: float = 24.0,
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

    # Apply a smooth 8 ms raised-cosine ramp so trimmed breaths never cut abruptly.
    micro_fade = max(0, int(round(0.008 * sample_rate)))
    trimmed = _apply_edge_fades(arr[start:end], micro_fade)
    return write_pcm16_mono_wav(trimmed, wav_path, sample_rate=sample_rate)


def compress_internal_silences(
    wav_path: Path,
    target_duration: float,
    threshold_db: float = -46.0,
    min_silence_ms: float = 165.0,
    keep_silence_ms: float = 95.0,
) -> float:
    """Shorten overly long internal pauses inside a TTS clip before applying atempo.

    Trims only internal quiet spans (never cutting speech syllables) using smooth
    6 ms raised-cosine crossfade splices so long Khmer sentences fit the video
    mouth-movement slot with less artificial speed-up and tighter lip-sync.
    Returns the resulting WAV duration in seconds.
    """
    with wave.open(str(wav_path), "rb") as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2:
            return get_wav_duration(wav_path)
        sample_rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    arr = np.frombuffer(raw, dtype=np.int16)
    cur_dur = float(arr.size) / float(sample_rate) if sample_rate > 0 else 0.0
    if arr.size == 0 or target_duration <= 0.0 or cur_dur <= target_duration * 1.02:
        return cur_dur

    hop = max(1, int(round(0.010 * sample_rate)))  # 10 ms frames
    num_frames = arr.size // hop
    if num_frames < 12:
        return cur_dur

    frames = arr[: num_frames * hop].reshape(num_frames, hop).astype(np.float32) / 32768.0
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    peak = float(np.max(rms)) if rms.size else 0.0
    if peak < 1e-4:
        return cur_dur

    thresh = max(10.0 ** (threshold_db / 20.0), peak * 0.045)
    silent = rms < thresh

    min_sil_frames = max(4, int(round(min_silence_ms / 10.0)))
    keep_sil_frames = max(2, int(round(keep_silence_ms / 10.0)))
    if keep_sil_frames >= min_sil_frames:
        return cur_dur

    # Find internal silent runs strictly bounded by non-silent speech on both sides.
    spans: list[tuple[int, int]] = []
    in_run = False
    run_start = 0
    for idx in range(num_frames):
        if silent[idx]:
            if not in_run:
                in_run = True
                run_start = idx
        else:
            if in_run:
                if run_start > 0 and (idx - run_start) >= min_sil_frames:
                    spans.append((run_start, idx))
                in_run = False

    if not spans:
        return cur_dur

    excess_frames = max(0, int(round((cur_dur - target_duration) / 0.010)))
    total_reducible = sum((e - s) - keep_sil_frames for s, e in spans)
    if excess_frames <= 0 or total_reducible <= 0:
        return cur_dur

    trim_ratio = min(1.0, float(excess_frames) / float(total_reducible))
    xfade = max(12, int(round(0.014 * sample_rate)))  # 14 ms velvety crossfade splice

    chunks: list[np.ndarray] = []
    cursor = 0
    for s_frame, e_frame in spans:
        reducible = (e_frame - s_frame) - keep_sil_frames
        remove_frames = int(round(reducible * trim_ratio))
        if remove_frames < 2:
            continue
        keep_total = (e_frame - s_frame) - remove_frames
        keep_left = keep_total // 2
        keep_right = keep_total - keep_left
        cut_start = min(arr.size, (s_frame + keep_left) * hop)
        cut_end = min(arr.size, (e_frame - keep_right) * hop)
        if cut_end <= cut_start or cut_start <= cursor:
            continue
        chunks.append(arr[cursor:cut_start].astype(np.float32))
        cursor = cut_end

    if not chunks:
        return cur_dur
    chunks.append(arr[cursor:].astype(np.float32))

    # Splice chunks with a short raised-cosine crossfade across each seam.
    out = chunks[0]
    for nxt in chunks[1:]:
        ov = min(xfade, out.size // 4, nxt.size // 4)
        if ov >= 4:
            t = np.linspace(0.0, np.pi, ov, endpoint=True, dtype=np.float32)
            fade_in = 0.5 * (1.0 - np.cos(t))
            fade_out = 1.0 - fade_in
            seam = out[-ov:] * fade_out + nxt[:ov] * fade_in
            out = np.concatenate([out[:-ov], seam, nxt[ov:]])
        else:
            out = np.concatenate([out, nxt])

    pcm = np.clip(np.rint(out), -32768, 32767).astype(np.int16)
    write_pcm16_mono_wav(pcm, wav_path, sample_rate=sample_rate)
    return float(pcm.size) / float(sample_rate)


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


def _apply_edge_fades(
    samples: np.ndarray,
    fade_samples: int,
    fade_out_samples: int | None = None,
) -> np.ndarray:
    """Apply smooth raised-cosine (half-Hann) fade-in/out ramps to prevent boundary clicks."""
    if fade_samples <= 0 or samples.size < 4:
        return samples
    in_len = min(fade_samples, samples.size // 4)
    out_req = fade_samples if fade_out_samples is None else max(0, fade_out_samples)
    out_len = min(out_req, samples.size // 3)
    if in_len <= 0 and out_len <= 0:
        return samples

    faded = _remove_dc_offset(samples).astype(np.float32, copy=True)
    # Raised-cosine S-curve has zero slope at both ends for silky, click-free transitions.
    if in_len > 0:
        t_in = np.linspace(0.0, np.pi, in_len, endpoint=True, dtype=np.float32)
        faded[:in_len] *= 0.5 * (1.0 - np.cos(t_in))
    if out_len > 0:
        t_out = np.linspace(0.0, np.pi, out_len, endpoint=True, dtype=np.float32)
        faded[-out_len:] *= (0.5 * (1.0 - np.cos(t_out)))[::-1]
    return np.clip(np.rint(faded), -32768, 32767).astype(np.int16)


def assemble_timeline_wav(
    segment_entries: list[tuple[float, Path]],
    output_wav_path: Path,
    total_duration: float = 0.0,
    sample_rate: int = 24000,
    fade_ms: float = 16.0,
) -> Path:
    """Place standardized mono PCM WAV segments onto a single silent timeline.

    Uses smooth raised-cosine edge fades (slightly longer natural decay tail)
    and float32 additive blending with gentle micro-crossfades on back-to-back
    segments so dubbed speech flows smoothly without clicks or abrupt cutoffs.
    """
    placed: list[tuple[int, np.ndarray]] = []
    cursor_sample = 0
    max_end_sample = max(0, int(round(total_duration * sample_rate)))
    fade_in_samples = max(0, int(round((fade_ms * 0.75 / 1000.0) * sample_rate)))
    fade_out_samples = max(0, int(round((fade_ms * 1.40 / 1000.0) * sample_rate)))
    crossfade_samples = max(0, int(round((fade_ms * 0.55 / 1000.0) * sample_rate)))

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
        arr = _apply_edge_fades(
            np.frombuffer(raw, dtype=np.int16),
            fade_in_samples,
            fade_out_samples=fade_out_samples,
        )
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
