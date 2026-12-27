"""Local CPU speaker diarization backed by sherpa-onnx."""

from __future__ import annotations

import os
import sys
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import requests

from pipeline.audio import load_pcm16_mono_wav

DEFAULT_GENDER_PITCH_THRESHOLD_HZ = 165.0

SEGMENTATION_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
)
EMBEDDING_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"
)
DEFAULT_MODELS_DIR = (
    Path(os.environ["KHMER_DUBBING_MODELS_DIR"])
    if os.environ.get("KHMER_DUBBING_MODELS_DIR")
    else Path(__file__).resolve().parent.parent / "models" / "diarization"
)


def _download_file(url: str, dest: Path) -> Path:
    """Download a file atomically via a temporary .part file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with tmp_path.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=65536):
                if chunk:
                    fh.write(chunk)
    tmp_path.replace(dest)
    return dest


def ensure_diarization_models(
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> tuple[Path, Path]:
    """Ensure Pyannote segmentation and 3D-Speaker embedding ONNX models exist locally."""
    models_dir.mkdir(parents=True, exist_ok=True)
    seg_dir = models_dir / "sherpa-onnx-pyannote-segmentation-3-0"
    seg_int8 = seg_dir / "model.int8.onnx"
    seg_fp32 = seg_dir / "model.onnx"

    if not seg_int8.is_file() and not seg_fp32.is_file():
        archive_path = models_dir / "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
        _download_file(SEGMENTATION_URL, archive_path)
        with tarfile.open(archive_path, "r:bz2") as tar:
            tar.extractall(path=models_dir, filter="data")
        archive_path.unlink(missing_ok=True)

    seg_model = seg_int8 if seg_int8.is_file() else seg_fp32
    if not seg_model.is_file():
        raise FileNotFoundError(
            f"Segmentation ONNX model not found after extraction in {seg_dir}"
        )

    emb_model = (
        models_dir / "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"
    )
    if not emb_model.is_file():
        _download_file(EMBEDDING_URL, emb_model)

    return seg_model, emb_model




def _num_threads() -> int:
    """Pick a sensible ONNX Runtime CPU thread count for diarization models."""
    try:
        return max(1, min(8, (os.cpu_count() or 2)))
    except Exception:
        return 2


def _create_diarizer(
    seg_model: Path,
    emb_model: Path,
    num_speakers: int | None,
    threshold: float,
    num_threads: int | None = None,
) -> Any:
    """Create a configured sherpa_onnx OfflineSpeakerDiarization instance."""
    import sherpa_onnx

    clustering = sherpa_onnx.FastClusteringConfig(
        num_clusters=num_speakers if num_speakers and num_speakers > 0 else -1,
        threshold=threshold,
    )
    threads = num_threads if (num_threads is not None and num_threads > 0) else _num_threads()
    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=str(seg_model)
            ),
            num_threads=threads,
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(emb_model), num_threads=threads
        ),
        clustering=clustering,
        min_duration_on=0.2,
        min_duration_off=0.5,
    )
    if not config.validate():
        raise ValueError("Invalid sherpa-onnx speaker diarization configuration.")
    return sherpa_onnx.OfflineSpeakerDiarization(config)


def _create_embedding_extractor(
    emb_model: Path,
    num_threads: int | None = None,
) -> Any:
    """Create a standalone sherpa_onnx speaker-embedding extractor."""
    import sherpa_onnx

    threads = (
        num_threads
        if (num_threads is not None and num_threads > 0)
        else min(2, _num_threads())
    )
    config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=str(emb_model), num_threads=threads
    )
    if not config.validate():
        raise ValueError("Invalid sherpa-onnx speaker embedding configuration.")
    return sherpa_onnx.SpeakerEmbeddingExtractor(config)


def _merge_speech_regions(
    regions: list[tuple[float, float]],
    duration_sec: float,
    pad_sec: float = 0.35,
    merge_gap_sec: float = 0.5,
) -> list[tuple[float, float]]:
    """Pad speech intervals, clamp to [0, duration_sec], and merge close neighbors."""
    if duration_sec <= 0.0 or not regions:
        return []
    padded: list[tuple[float, float]] = []
    for s, e in regions:
        lo = max(0.0, float(s) - pad_sec)
        hi = min(duration_sec, float(e) + pad_sec)
        if hi > lo:
            padded.append((lo, hi))
    if not padded:
        return []
    padded.sort(key=lambda item: item[0])
    merged: list[list[float]] = [[padded[0][0], padded[0][1]]]
    for lo, hi in padded[1:]:
        if lo <= merged[-1][1] + merge_gap_sec:
            if hi > merged[-1][1]:
                merged[-1][1] = hi
        else:
            merged.append([lo, hi])
    return [(s, e) for s, e in merged]


def _compact_audio_regions(
    samples: np.ndarray,
    regions: list[tuple[float, float]],
    sample_rate: int = 16000,
    sep_sec: float = 0.6,
) -> tuple[np.ndarray, list[tuple[float, float, float, float]]]:
    """Concatenate speech regions with zero-silence separators and return timeline mapping."""
    if samples.size == 0 or not regions:
        return np.zeros(0, dtype=np.float32), []
    sep_samples = max(0, int(round(sep_sec * sample_rate)))
    sep_buf = np.zeros(sep_samples, dtype=np.float32) if sep_samples > 0 else None
    chunks: list[np.ndarray] = []
    mapping: list[tuple[float, float, float, float]] = []
    cursor_samples = 0
    for orig_s, orig_e in regions:
        s_idx = max(0, int(round(orig_s * sample_rate)))
        e_idx = min(samples.size, int(round(orig_e * sample_rate)))
        if e_idx <= s_idx:
            continue
        if chunks and sep_buf is not None:
            chunks.append(sep_buf)
            cursor_samples += sep_samples
        seg = np.asarray(samples[s_idx:e_idx], dtype=np.float32)
        comp_s = cursor_samples / float(sample_rate)
        cursor_samples += seg.size
        comp_e = cursor_samples / float(sample_rate)
        chunks.append(seg)
        mapping.append((comp_s, comp_e, s_idx / float(sample_rate), e_idx / float(sample_rate)))
    if not chunks:
        return np.zeros(0, dtype=np.float32), []
    return np.concatenate(chunks), mapping


def _remap_compacted_turns(
    turns: list[dict[str, Any]],
    mapping: list[tuple[float, float, float, float]],
    min_overlap_sec: float = 0.05,
) -> list[dict[str, Any]]:
    """Map turns on compacted audio back onto the original timeline."""
    if not turns or not mapping:
        return []
    remapped: list[dict[str, Any]] = []
    for turn in turns:
        t_s = float(turn["start"])
        t_e = float(turn["end"])
        spk = str(turn["speaker"])
        for comp_s, comp_e, orig_s, _orig_e in mapping:
            ov_s = max(t_s, comp_s)
            ov_e = min(t_e, comp_e)
            if ov_e - ov_s >= min_overlap_sec:
                remapped.append(
                    {
                        "start": round(orig_s + (ov_s - comp_s), 3),
                        "end": round(orig_s + (ov_e - comp_s), 3),
                        "speaker": spk,
                    }
                )
    remapped.sort(key=lambda item: (float(item["start"]), float(item["end"])))
    return remapped


def diarize_audio(
    audio_path: Path,
    num_speakers: int | None = None,
    threshold: float = 0.65,
    models_dir: Path = DEFAULT_MODELS_DIR,
    refine: bool = True,
    samples: np.ndarray | None = None,
    num_threads: int | None = None,
    speech_regions: list[tuple[float, float]] | None = None,
) -> list[dict[str, Any]]:
    """Run local speaker diarization on a 16 kHz mono WAV file.

    Returns time-sorted turns ``{"start", "end", "speaker"}``. When ``refine`` is
    enabled the raw sherpa-onnx clustering is post-processed with a gender-aware
    pass (pitch + speaker embeddings) that splits mixed male/female clusters,
    re-assigns outlier chunks, and merges over-split speakers; refined turns also
    carry a speaker-level ``"gender"`` field ("male"/"female") and ``"pitch_hz"``
    when known.
    """
    if samples is None:
        if not audio_path.is_file():
            raise FileNotFoundError(f"Input audio file not found: {audio_path}")
        samples_arr = load_pcm16_mono_wav(audio_path, expected_rate=16000)
    else:
        samples_arr = np.asarray(samples, dtype=np.float32)

    if samples_arr.size == 0:
        return []
    if speech_regions is not None and len(speech_regions) == 0:
        return []

    seg_model, emb_model = ensure_diarization_models(models_dir=models_dir)
    diarizer_kwargs: dict[str, Any] = {
        "seg_model": seg_model,
        "emb_model": emb_model,
        "num_speakers": num_speakers,
        "threshold": threshold,
    }
    if num_threads is not None:
        diarizer_kwargs["num_threads"] = num_threads
    diarizer = _create_diarizer(**diarizer_kwargs)

    diarize_input = samples_arr
    compaction_mapping: list[tuple[float, float, float, float]] = []
    if speech_regions:
        total_dur = samples_arr.size / 16000.0
        merged = _merge_speech_regions(speech_regions, total_dur)
        merged_dur = sum(e - s for s, e in merged)
        if merged and merged_dur <= 0.85 * total_dur:
            compacted, mapping = _compact_audio_regions(
                samples_arr, merged, sample_rate=16000, sep_sec=0.6
            )
            if compacted.size > 0 and mapping:
                diarize_input = compacted
                compaction_mapping = mapping

    result = diarizer.process(diarize_input).sort_by_start_time()
    turns = [
        {
            "start": round(float(seg.start), 3),
            "end": round(float(seg.end), 3),
            "speaker": f"SPEAKER_{int(seg.speaker):02d}",
        }
        for seg in result
    ]
    if compaction_mapping:
        turns = _remap_compacted_turns(turns, compaction_mapping)
    if not refine or not turns:
        return turns

    try:
        extractor = _create_embedding_extractor(emb_model)
    except Exception as exc:  # pragma: no cover - depends on local runtime
        print(
            f"[diarize] Speaker refinement skipped (embedding model unavailable: {exc}).",
            file=sys.stderr,
            flush=True,
        )
        return turns

    def _embed(chunk: np.ndarray) -> np.ndarray | None:
        stream = extractor.create_stream()
        stream.accept_waveform(16000, np.ascontiguousarray(chunk, dtype=np.float32))
        stream.input_finished()
        if not extractor.is_ready(stream):
            return None
        return np.asarray(extractor.compute(stream), dtype=np.float32)

    try:
        return refine_speaker_turns(
            samples_arr,
            turns,
            embed_fn=_embed,
            num_speakers=num_speakers,
        )
    except Exception as exc:  # never let refinement break the pipeline
        print(
            f"[diarize] Speaker refinement failed ({exc}); using raw diarization.",
            file=sys.stderr,
            flush=True,
        )
        return turns


def assign_speakers(
    transcript_segments: list[dict[str, Any]],
    speaker_turns: list[dict[str, Any]],
    default_speaker: str = "SPEAKER_00",
) -> list[dict[str, Any]]:
    """Assign speaker labels to transcript segments by maximum time overlap."""
    if not speaker_turns:
        return [
            {**seg, "speaker": seg.get("speaker", default_speaker)}
            for seg in transcript_segments
        ]

    updated: list[dict[str, Any]] = []
    for seg in transcript_segments:
        t_start = float(seg["start"])
        t_end = float(seg["end"])
        overlap_by_speaker: dict[str, float] = {}

        for turn in speaker_turns:
            overlap = min(t_end, float(turn["end"])) - max(t_start, float(turn["start"]))
            if overlap > 0:
                spk = str(turn["speaker"])
                overlap_by_speaker[spk] = overlap_by_speaker.get(spk, 0.0) + overlap

        if overlap_by_speaker:
            chosen = max(overlap_by_speaker, key=overlap_by_speaker.__getitem__)
        else:
            midpoint = 0.5 * (t_start + t_end)
            nearest = min(
                speaker_turns,
                key=lambda turn: abs(
                    0.5 * (float(turn["start"]) + float(turn["end"])) - midpoint
                ),
            )
            chosen = str(nearest["speaker"])

        updated.append({**seg, "speaker": chosen})
    return updated


def speaker_genders_from_turns(speaker_turns: list[dict[str, Any]]) -> dict[str, str]:
    """Collect speaker-level gender labels emitted by refined diarization turns."""
    genders: dict[str, str] = {}
    for turn in speaker_turns:
        gender = turn.get("gender")
        if gender in ("male", "female"):
            genders[str(turn["speaker"])] = str(gender)
    return genders


def speaker_pitches_from_turns(speaker_turns: list[dict[str, Any]]) -> dict[str, float]:
    """Collect speaker-level median F0 pitches (Hz) emitted by refined diarization turns."""
    pitches: dict[str, float] = {}
    for turn in speaker_turns:
        pitch = turn.get("pitch_hz")
        if isinstance(pitch, (int, float)) and float(pitch) > 0:
            pitches[str(turn["speaker"])] = round(float(pitch), 1)
    return pitches


# --------------------------------------------------------------------------- #
# Pitch (F0) estimation
# --------------------------------------------------------------------------- #

PITCH_FMIN_HZ = 65.0
PITCH_FMAX_HZ = 420.0


def _speech_bandpass_for_pitch(
    samples: np.ndarray,
    sample_rate: int = 16000,
    low_hz: float = 75.0,
    high_hz: float = 3200.0,
    bass_shelf_hz: float = 162.0,
    bass_shelf_gain: float = 0.12,
) -> np.ndarray:
    """Zero-phase speech-band filter with a -18 dB bass shelf before YIN F0 tracking.

    Heavy cinema/drama BGM bass (70-150 Hz) easily dominates time-domain YIN and
    drags female dialogue down into male pitch. Attenuating 75-162 Hz by ~18 dB
    stops BGM bass from hijacking female voices while keeping male voices intact
    via their rich upper harmonics (2*F0, 3*F0, 4*F0...) plus residual F0.
    """
    n = samples.size
    if n < 256 or sample_rate <= 0:
        return samples.astype(np.float32, copy=False)
    nfft = _next_smooth_fft_len(n)
    spec = np.fft.rfft(samples.astype(np.float32, copy=False), n=nfft)
    freqs = np.fft.rfftfreq(nfft, d=1.0 / float(sample_rate))
    gain = np.ones_like(freqs, dtype=np.float32)

    lo_stop = max(20.0, low_hz - 13.0)
    shelf_knee = max(low_hz, bass_shelf_hz - 20.0)
    hi_stop = min(sample_rate * 0.49, high_hz + 400.0)

    gain[freqs <= lo_stop] = 0.0
    lo_trans = (freqs > lo_stop) & (freqs < low_hz)
    if np.any(lo_trans):
        gain[lo_trans] = bass_shelf_gain * 0.5 * (
            1.0 - np.cos(np.pi * (freqs[lo_trans] - lo_stop) / max(1.0, low_hz - lo_stop))
        )
    shelf_flat = (freqs >= low_hz) & (freqs <= shelf_knee)
    if np.any(shelf_flat):
        gain[shelf_flat] = bass_shelf_gain
    shelf_trans = (freqs > shelf_knee) & (freqs < bass_shelf_hz)
    if np.any(shelf_trans):
        gain[shelf_trans] = bass_shelf_gain + (1.0 - bass_shelf_gain) * 0.5 * (
            1.0
            - np.cos(
                np.pi
                * (freqs[shelf_trans] - shelf_knee)
                / max(1.0, bass_shelf_hz - shelf_knee)
            )
        )
    gain[freqs >= hi_stop] = 0.0
    hi_trans = (freqs > high_hz) & (freqs < hi_stop)
    if np.any(hi_trans):
        gain[hi_trans] = 0.5 * (
            1.0 + np.cos(np.pi * (freqs[hi_trans] - high_hz) / max(1.0, hi_stop - high_hz))
        )
    filtered = np.fft.irfft(spec * gain, n=nfft)[:n]
    return filtered.astype(np.float32, copy=False)


def _next_smooth_fft_len(n: int) -> int:
    """Return smallest 2^a * 3^b >= max(1, n) for fast NumPy FFT."""
    target = max(1, int(n))
    best = 1
    while best < target:
        best *= 2
    p2 = 1
    while p2 < target:
        val = p2
        while val < target:
            val *= 3
        if val < best:
            best = val
        p2 *= 2
    return best


def _yin_f0_track(
    samples: np.ndarray,
    sample_rate: int = 16000,
    fmin: float = PITCH_FMIN_HZ,
    fmax: float = PITCH_FMAX_HZ,
    max_frames: int = 1200,
) -> np.ndarray:
    """Return per-frame F0 values (Hz) of voiced frames using the YIN algorithm.

    Frames are spread evenly over the whole signal (capped at ``max_frames``) so
    long inputs are represented fairly instead of only their first seconds.
    """
    if samples.size < 1024 or sample_rate <= 0:
        return np.zeros(0, dtype=np.float64)
    raw_x = samples.astype(np.float32, copy=False)
    if float(np.max(np.abs(raw_x))) < 1e-4:
        return np.zeros(0, dtype=np.float64)
    x = _speech_bandpass_for_pitch(raw_x, sample_rate=sample_rate)
    if float(np.max(np.abs(x))) < 1e-4:
        return np.zeros(0, dtype=np.float64)

    window = int(round(0.032 * sample_rate))
    min_lag = max(2, int(np.ceil(sample_rate / fmax)))
    max_lag = min(window - 2, int(np.ceil(sample_rate / fmin)))
    frame_len = window + max_lag
    hop = max(1, window // 2)
    if x.size < frame_len or min_lag >= max_lag:
        return np.zeros(0, dtype=np.float64)

    starts = np.arange(0, x.size - frame_len + 1, hop)
    if starts.size > max_frames:
        starts = starts[np.linspace(0, starts.size - 1, max_frames).astype(int)]

    # Energy gate relative to the loud part of this signal (robust to clicks).
    win_view = np.lib.stride_tricks.sliding_window_view(x, window)
    rms = np.sqrt(np.mean(np.square(win_view[starts], dtype=np.float64), axis=1))
    loud = float(np.percentile(rms, 90)) if rms.size else 0.0
    rms_thresh = max(0.004, 0.2 * loud)

    active_starts = starts[rms >= rms_thresh]
    if active_starts.size == 0:
        return np.zeros(0, dtype=np.float64)

    frames = np.lib.stride_tricks.sliding_window_view(x, frame_len)[active_starts].astype(
        np.float64
    )
    frames -= np.mean(frames, axis=1, keepdims=True)
    a = frames[:, :window]
    a_sq = np.sum(a * a, axis=1, keepdims=True)

    m = frames.shape[0]
    cs = np.empty((m, frame_len + 1), dtype=np.float64)
    cs[:, 0] = 0.0
    np.cumsum(frames * frames, axis=1, out=cs[:, 1:])
    b_sq = cs[:, window:] - cs[:, :-window]

    nfft = _next_smooth_fft_len(frame_len)
    f_fft = np.fft.rfft(frames, n=nfft, axis=1)
    a_fft = np.fft.rfft(a, n=nfft, axis=1)
    xcorr = np.fft.irfft(f_fft * np.conj(a_fft), n=nfft, axis=1)[:, : max_lag + 1]

    d = np.maximum(0.0, a_sq + b_sq - 2.0 * xcorr)
    d[:, 0] = 0.0

    cmndf = np.ones_like(d)
    idx = np.arange(1, max_lag + 1, dtype=np.float64)
    rsum = np.cumsum(d[:, 1:], axis=1)
    valid = rsum > 1e-12
    cmndf[:, 1:][valid] = (d[:, 1:] * idx)[valid] / rsum[valid]

    search = cmndf[:, min_lag : max_lag + 1]
    is_below = search < 0.14
    is_non_decreasing = np.ones_like(search, dtype=bool)
    is_non_decreasing[:, :-1] = search[:, 1:] >= search[:, :-1]
    is_non_increasing_from_left = search <= cmndf[:, min_lag - 1 : max_lag]
    is_valley = is_below & is_non_decreasing & is_non_increasing_from_left
    has_below = np.any(is_valley, axis=1)

    best_rel = np.argmin(search, axis=1)
    best_val = search[np.arange(m), best_rel]
    keep = has_below | (best_val < 0.28)
    if not np.any(keep):
        return np.zeros(0, dtype=np.float64)

    tau_all = np.where(
        has_below,
        np.argmax(is_valley, axis=1) + min_lag,
        best_rel + min_lag,
    )
    tau_k = tau_all[keep].copy()
    cm_k = cmndf[keep]
    a_mag_k = np.abs(a_fft[keep])
    max_bin = a_mag_k.shape[1] - 1
    row_k = np.arange(tau_k.size)

    # Subharmonic / octave-doubling verification: compressed male speech often
    # has a weak 1st harmonic and strong 2nd harmonic, causing a shallow dip at
    # tau = T/2 (e.g. 220 Hz) while the true fundamental sits at 2*tau (110 Hz).
    for r in range(tau_k.size):
        t0 = int(tau_k[r])
        c0 = float(cm_k[r, t0])
        if c0 <= 0.04 or t0 * 2 > max_lag - 1:
            continue
        f_cur = float(sample_rate) / float(t0)
        if f_cur < max(150.0, fmin * 2.0):
            continue
        lo_d = max(min_lag, 2 * t0 - 2)
        hi_d = min(max_lag, 2 * t0 + 2)
        sub_slice = cm_k[r, lo_d : hi_d + 1]
        rel_d = int(np.argmin(sub_slice))
        tau_d = lo_d + rel_d
        c_d = float(sub_slice[rel_d])
        # Case 1: double-period valley is dramatically deeper than half-period
        # dip (strong missing/weak-fundamental male periodicity where odd
        # harmonics 3*F0, 5*F0 cancel at T/2 and align cleanly at T).
        if c_d < c0 * 0.45 and c_d < 0.22:
            tau_k[r] = tau_d
            continue
        # Case 2: moderately deeper double-period valley confirmed by real FFT
        # energy at f_cur/2 or 1.5*f_cur (3rd harmonic of f_cur/2), guarding
        # against unrelated bass notes halving a female voice.
        if c_d < c0 * 0.85 and c_d < 0.14:
            b_cur = int(round(f_cur * nfft / float(sample_rate)))
            b_half = int(round((f_cur * 0.5) * nfft / float(sample_rate)))
            b_three_half = int(round((f_cur * 1.5) * nfft / float(sample_rate)))
            if 1 <= b_half < b_cur <= max_bin:
                m_cur = float(np.max(a_mag_k[r, max(0, b_cur - 1) : min(max_bin + 1, b_cur + 2)]))
                m_half = float(a_mag_k[r, b_half])
                m_3h = float(a_mag_k[r, b_three_half]) if b_three_half <= max_bin else 0.0
                if m_cur > 1e-9 and (m_half >= 0.30 * m_cur or m_3h >= 0.25 * m_cur):
                    tau_k[r] = tau_d

    c_mid = cm_k[row_k, tau_k]
    c_prev = cm_k[row_k, np.maximum(tau_k - 1, 0)]
    c_next = cm_k[row_k, np.minimum(tau_k + 1, max_lag)]

    denom = 2.0 * (2.0 * c_mid - c_prev - c_next)
    interior = (tau_k > min_lag) & (tau_k < max_lag) & (np.abs(denom) > 1e-12)
    tau_f = tau_k.astype(np.float64)
    tau_f[interior] = tau_k[interior] + (c_prev[interior] - c_next[interior]) / denom[interior]

    f0 = sample_rate / tau_f
    return f0[(f0 >= fmin) & (f0 <= fmax)]


def estimate_spectral_gender_score(
    samples: np.ndarray,
    sample_rate: int = 16000,
    *,
    clean_vocals: bool = True,
) -> float:
    """Estimate vocal-tract/formant gender evidence in [-2.0, +2.0] (>0 female, <0 male).

    Uses voiced-frame formant spectral balance (320-3400 Hz) and—when isolated
    vocals are available—low-fundamental band presence (85-155 Hz) to resolve
    borderline pitch voices (145-195 Hz) without relying on pitch alone.
    """
    if samples.size < 1024 or sample_rate <= 0:
        return 0.0
    x = samples.astype(np.float32, copy=False)
    if float(np.max(np.abs(x))) < 1e-4:
        return 0.0

    window = int(round(0.032 * sample_rate))
    hop = max(1, window // 2)
    if x.size < window * 2:
        return 0.0

    starts = np.arange(0, x.size - window + 1, hop)
    if starts.size > 240:
        starts = starts[np.linspace(0, starts.size - 1, 240).astype(int)]

    frames = np.lib.stride_tricks.sliding_window_view(x, window)[starts].astype(np.float64)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    loud = float(np.percentile(rms, 90)) if rms.size else 0.0
    if loud < 0.004:
        return 0.0
    active = frames[rms >= max(0.004, 0.25 * loud)]
    if active.shape[0] < 3:
        return 0.0

    hann = np.hanning(window)
    nfft = _next_smooth_fft_len(window)
    spec = np.fft.rfft(active * hann[None, :], n=nfft, axis=1)
    power = np.mean(np.abs(spec) ** 2, axis=0)
    freqs = np.fft.rfftfreq(nfft, d=1.0 / float(sample_rate))

    total_p = float(np.sum(power[freqs >= 60.0]))
    if total_p <= 1e-12:
        return 0.0
    vocal_p = float(np.sum(power[(freqs >= 100.0) & (freqs <= 3800.0)]))
    if vocal_p / total_p < 0.45:
        return 0.0

    formant_mask = (freqs >= 320.0) & (freqs <= 3400.0)
    formant_p = power[formant_mask]
    formant_sum = float(np.sum(formant_p))
    if formant_sum <= 1e-12:
        return 0.0
    centroid_hz = float(np.sum(freqs[formant_mask] * formant_p) / formant_sum)
    # Male formant centroid centers ~1000-1220 Hz; female centers ~1380-1850 Hz.
    centroid_score = float(np.clip((centroid_hz - 1300.0) / 360.0, -2.0, 2.0))

    if not clean_vocals:
        # On unseparated BGM mixes, low bass (<200 Hz) can mimic male F0; use
        # only the formant-band centroid with conservative damping.
        return round(float(np.clip(centroid_score * 0.65, -1.5, 1.5)), 3)

    f0_band_p = float(np.sum(power[(freqs >= 85.0) & (freqs <= 380.0)]))
    if f0_band_p <= 1e-12:
        return round(centroid_score, 3)
    low_f0_share = float(np.sum(power[(freqs >= 85.0) & (freqs <= 155.0)]) / f0_band_p)
    # Male voices concentrate F0 energy in 85-155 Hz (>0.45); female voices (<0.20).
    low_band_score = float(np.clip((0.32 - low_f0_share) / 0.22, -2.0, 2.0))
    return round(float(np.clip(0.45 * centroid_score + 0.55 * low_band_score, -2.0, 2.0)), 3)


def _robust_pitch_from_track(f0_values: np.ndarray, min_frames: int = 5) -> float | None:
    """Robust median F0 with octave-error correction and outlier trimming."""
    if f0_values.size < min_frames:
        return None
    log_f0 = np.log2(f0_values)
    center = float(np.median(log_f0))
    # Fold octave jumps (pitch-halving/doubling errors) back towards the center.
    diff = log_f0 - center
    log_f0 = np.where(np.abs(diff - 1.0) < 0.3, log_f0 - 1.0, log_f0)
    log_f0 = np.where(np.abs(diff + 1.0) < 0.3, log_f0 + 1.0, log_f0)
    center = float(np.median(log_f0))
    kept = log_f0[np.abs(log_f0 - center) < 0.5]
    if kept.size < min_frames:
        return None
    return float(2.0 ** np.median(kept))


def estimate_pitch_hz(
    samples: np.ndarray,
    sample_rate: int = 16000,
    fmin: float = PITCH_FMIN_HZ,
    fmax: float = PITCH_FMAX_HZ,
) -> float | None:
    """Estimate the robust median fundamental pitch (F0 in Hz) of voiced speech."""
    track = _yin_f0_track(samples, sample_rate=sample_rate, fmin=fmin, fmax=fmax)
    return _robust_pitch_from_track(track)


def _pitch_gender_logit(pitch_hz: float | None) -> float:
    """Soft gender evidence from pitch: >0 favours female, <0 favours male."""
    if pitch_hz is None or pitch_hz <= 0:
        return 0.0
    value = (np.log2(pitch_hz) - np.log2(DEFAULT_GENDER_PITCH_THRESHOLD_HZ)) / 0.12
    return float(np.clip(value, -4.0, 4.0))


def classify_gender_from_pitch(
    pitch_hz: float | None,
    threshold_hz: float = DEFAULT_GENDER_PITCH_THRESHOLD_HZ,
) -> str | None:
    """Classify speaker voice gender ('male' or 'female') from median F0 Hz."""
    if pitch_hz is None or pitch_hz <= 0:
        return None
    return "male" if pitch_hz < threshold_hz else "female"


def detect_speaker_pitches(
    audio_path: Path,
    segments: list[dict[str, Any]],
    sample_rate: int = 16000,
    samples: np.ndarray | None = None,
) -> dict[str, float]:
    """Estimate robust median pitch (Hz) per speaker label from a 16 kHz mono WAV.

    F0 frames are tracked per segment (each segment contributes evenly spread
    frames) and pooled per speaker, so a speaker's pitch reflects all of their
    speech rather than only the first few seconds.
    """
    if not segments:
        return {}
    if samples is None:
        if audio_path is None or not audio_path.is_file():
            return {}
        samples_arr = load_pcm16_mono_wav(audio_path, expected_rate=sample_rate)
    else:
        samples_arr = np.asarray(samples, dtype=np.float32)
    if samples_arr.size == 0:
        return {}

    tracks_by_speaker: dict[str, list[np.ndarray]] = {}
    for seg in segments:
        spk = str(seg.get("speaker") or "SPEAKER_00")
        start_idx = max(0, int(round(float(seg.get("start", 0.0)) * sample_rate)))
        end_idx = min(samples_arr.size, int(round(float(seg.get("end", 0.0)) * sample_rate)))
        if end_idx - start_idx < 1024:
            continue
        seconds = (end_idx - start_idx) / sample_rate
        track = _yin_f0_track(
            samples_arr[start_idx:end_idx],
            sample_rate=sample_rate,
            max_frames=max(40, int(seconds * 20)),
        )
        if track.size:
            tracks_by_speaker.setdefault(spk, []).append(track)

    pitches: dict[str, float] = {}
    for spk, tracks in tracks_by_speaker.items():
        pitch_hz = _robust_pitch_from_track(np.concatenate(tracks))
        if pitch_hz is not None:
            pitches[spk] = round(pitch_hz, 1)
    return pitches


def detect_speaker_genders(
    audio_path: Path,
    segments: list[dict[str, Any]],
    threshold_hz: float = DEFAULT_GENDER_PITCH_THRESHOLD_HZ,
    samples: np.ndarray | None = None,
) -> dict[str, str]:
    """Infer 'male'/'female' per speaker from acoustic F0 pitch."""
    pitches = (
        detect_speaker_pitches(audio_path, segments, samples=samples)
        if samples is not None
        else detect_speaker_pitches(audio_path, segments)
    )
    genders: dict[str, str] = {}
    for spk, pitch_hz in pitches.items():
        gender = classify_gender_from_pitch(pitch_hz, threshold_hz=threshold_hz)
        if gender is not None:
            genders[spk] = gender
    return genders


# --------------------------------------------------------------------------- #
# Gender-aware speaker refinement
# --------------------------------------------------------------------------- #

UNIT_TARGET_SECONDS = 2.0  # long turns are cut into ~2 s analysis units
UNIT_MIN_SECONDS = 0.45  # allow fast dialogue lines (~0.5s) to be re-assigned
EMBED_MIN_SECONDS = 0.35
STRONG_GENDER_LOGIT = 1.8  # |logit| above this = confident gender for a unit
SPLIT_GENDER_LOGIT = 1.2  # |logit| for detecting mixed male+female clusters
SPLIT_MAX_SIMILARITY = 0.60  # only split by gender when embeddings also differ
JOIN_SIMILARITY = 0.45  # min cosine sim to move a unit into an existing speaker
REASSIGN_MARGIN = 0.12  # cosine-sim margin required to re-assign a unit
REASSIGN_UNCONDITIONAL_SIM = 0.76  # strong same-speaker match overrides noisy pitch
MERGE_SIMILARITY = 0.45  # same-gender speakers above this centroid sim are merged (prevents mood splits)
SAME_SPEAKER_SIMILARITY = 0.78  # unambiguous same-speaker centroid sim (overrides noisy pitch)
OPPOSITE_GENDER_OVERRIDE_SIM = 0.86  # require near-identical embeddings to merge opposite genders
MIN_SPEAKER_SECONDS = 1.0  # floor for folding tiny noise clusters
CAMEO_MIN_SECONDS = 0.55  # preserve clear opposite-gender cameos >= 0.55s
MAX_AUTO_SPEAKERS = 6  # cap auto-detected speakers to avoid 15+ ghost speakers
MAX_AUTO_PER_GENDER = 3  # cap same-gender auto speakers to prevent 1 actor fragmenting into 4 voices


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


def _normalize(vec: np.ndarray) -> np.ndarray | None:
    norm = float(np.linalg.norm(vec))
    if not np.isfinite(norm) or norm < 1e-8:
        return None
    return (vec / norm).astype(np.float32)


def _split_turns_into_units(
    turns: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Cut diarization turns into short analysis units (keeps label + turn id)."""
    units: list[dict[str, Any]] = []
    for turn_id, turn in enumerate(turns):
        start = float(turn["start"])
        end = float(turn["end"])
        dur = end - start
        if dur <= 0:
            continue
        pieces = max(1, int(round(dur / UNIT_TARGET_SECONDS)))
        while pieces > 1 and dur / pieces < UNIT_MIN_SECONDS:
            pieces -= 1
        step = dur / pieces
        for k in range(pieces):
            u_start = start + k * step
            u_end = end if k == pieces - 1 else start + (k + 1) * step
            units.append(
                {
                    "start": u_start,
                    "end": u_end,
                    "dur": u_end - u_start,
                    "label": str(turn["speaker"]),
                    "turn": turn_id,
                }
            )
    return units


def _embedding_gender_logits(
    embs: np.ndarray,
    has_emb: np.ndarray,
    pitch_hz: np.ndarray,
    pitch_logits: np.ndarray,
    pitch_weights: np.ndarray,
) -> np.ndarray | None:
    """Self-trained gender direction in speaker-embedding space.

    Units whose pitch is unambiguous (and below 300 Hz to avoid octave-doubled
    noise) act as pseudo-labels; the difference of the female/male embedding
    means gives a direction that captures timbre (vocal tract) cues, which lets
    ambiguous-pitch units (high male / low female voices, music-contaminated
    pitch) be classified by how they actually sound.
    """
    plausible = (pitch_hz > 0.0) & (pitch_hz < 420.0)
    conf = (
        has_emb
        & plausible
        & (pitch_weights >= 0.5)
        & (np.abs(pitch_logits) >= STRONG_GENDER_LOGIT)
    )
    fem = conf & (pitch_logits > 0)
    mal = conf & (pitch_logits < 0)
    if fem.sum() < 2 or mal.sum() < 2:
        return None
    mu_f = _normalize(embs[fem].mean(axis=0))
    mu_m = _normalize(embs[mal].mean(axis=0))
    if mu_f is None or mu_m is None or _cos(mu_f, mu_m) > 0.85:
        return None
    diff = (embs @ mu_f) - (embs @ mu_m)
    logits = np.clip(6.0 * diff, -3.5, 3.5)
    logits[~has_emb] = 0.0
    return logits


def refine_speaker_turns(
    samples: np.ndarray,
    turns: list[dict[str, Any]],
    embed_fn: Any,
    num_speakers: int | None = None,
    sample_rate: int = 16000,
) -> list[dict[str, Any]]:
    """Gender-aware post-processing of raw diarization turns.

    Steps:
      1. Cut turns into ~2 s units; compute a speaker embedding and F0 per unit.
      2. Score each unit's gender from pitch, plus a self-trained timbre
         (embedding) direction when both genders are present.
      3. Pull confidently opposite-gender units out of each speaker cluster
         (into the closest same-gender speaker, or a new speaker).
      4. Re-assign units that are clearly closer to another compatible speaker.
      5. Merge over-split same-gender speakers and fold tiny speakers.
      6. Relabel speakers by first appearance and rebuild contiguous turns,
         tagging each turn with its speaker-level gender.
    """
    units = _split_turns_into_units(turns)
    if not units:
        return turns

    n = len(units)
    dim = 0
    raw_embs: list[np.ndarray | None] = []
    f0_tracks: list[np.ndarray] = []
    for unit in units:
        a = max(0, int(round(unit["start"] * sample_rate)))
        b = min(samples.size, int(round(unit["end"] * sample_rate)))
        chunk = samples[a:b]
        emb = None
        if chunk.size >= int(EMBED_MIN_SECONDS * sample_rate):
            raw = embed_fn(chunk)
            if raw is not None:
                emb = _normalize(np.asarray(raw, dtype=np.float32))
                if emb is not None:
                    dim = emb.size
        raw_embs.append(emb)
        f0_tracks.append(
            _yin_f0_track(chunk, sample_rate=sample_rate, max_frames=200)
            if chunk.size
            else np.zeros(0)
        )

    has_emb = np.array([e is not None for e in raw_embs], dtype=bool)
    embs = np.zeros((n, max(dim, 1)), dtype=np.float32)
    for i, emb in enumerate(raw_embs):
        if emb is not None:
            embs[i] = emb
    durs = np.array([u["dur"] for u in units], dtype=np.float64)

    # --- 2. gender evidence per unit ---------------------------------------
    hop_seconds = 0.016
    pitch_hz = np.array(
        [_robust_pitch_from_track(t, min_frames=4) or 0.0 for t in f0_tracks]
    )
    voiced_sec = np.array([t.size * hop_seconds for t in f0_tracks])
    pitch_logits = np.array([_pitch_gender_logit(p if p > 0 else None) for p in pitch_hz])
    pitch_weights = np.clip(voiced_sec / 0.6, 0.0, 1.0)
    emb_logits = _embedding_gender_logits(
        embs, has_emb, pitch_hz, pitch_logits, pitch_weights
    )
    gender_logit = pitch_weights * pitch_logits
    if emb_logits is not None:
        # Weight ERes2Net vocal-tract timbre above raw pitch so shouting male
        # lines (high F0, male timbre) don't get falsely flipped to female.
        gender_logit = 0.75 * gender_logit + 1.35 * emb_logits
    gender_logit = np.clip(gender_logit, -5.0, 5.0)

    labels = [u["label"] for u in units]
    new_label_counter = [0]

    def _new_label() -> str:
        new_label_counter[0] += 1
        return f"_NEW_{new_label_counter[0]:02d}"

    def _stats() -> dict[str, dict[str, Any]]:
        stats: dict[str, dict[str, Any]] = {}
        for i, lab in enumerate(labels):
            st = stats.setdefault(
                lab, {"dur": 0.0, "g": 0.0, "emb": np.zeros(embs.shape[1]), "ew": 0.0}
            )
            st["dur"] += durs[i]
            st["g"] += durs[i] * gender_logit[i]
            if has_emb[i]:
                st["emb"] = st["emb"] + durs[i] * embs[i]
                st["ew"] += durs[i]
        for st in stats.values():
            st["gender_score"] = st["g"] / max(st["dur"], 1e-9)
            st["centroid"] = _normalize(st["emb"]) if st["ew"] > 0 else None
        return stats

    def _gender_of(score: float, strong: float = 0.75) -> int:
        if score >= strong:
            return 1
        if score <= -strong:
            return -1
        return 0

    def _merge(src: str, dst: str) -> None:
        for i in range(n):
            if labels[i] == src:
                labels[i] = dst

    def _compatible(sa: dict[str, Any], sb: dict[str, Any]) -> bool:
        ga, gb = _gender_of(sa["gender_score"]), _gender_of(sb["gender_score"])
        return ga == 0 or gb == 0 or ga == gb

    # --- 3a. split mixed male+female clusters (including 50/50 mixes) --------
    for lab in sorted(set(labels)):
        idxs = [i for i in range(n) if labels[i] == lab]
        mal_idx = [i for i in idxs if gender_logit[i] <= -SPLIT_GENDER_LOGIT]
        fem_idx = [i for i in idxs if gender_logit[i] >= SPLIT_GENDER_LOGIT]
        if (
            sum(durs[i] for i in mal_idx) < MIN_SPEAKER_SECONDS
            or sum(durs[i] for i in fem_idx) < MIN_SPEAKER_SECONDS
        ):
            continue
        c_m = (
            _normalize(sum(durs[i] * embs[i] for i in mal_idx if has_emb[i]))
            if any(has_emb[i] for i in mal_idx)
            else None
        )
        c_f = (
            _normalize(sum(durs[i] * embs[i] for i in fem_idx if has_emb[i]))
            if any(has_emb[i] for i in fem_idx)
            else None
        )
        # Only split if embeddings also show two distinct voices (not pitch drift).
        if c_m is not None and c_f is not None and _cos(c_m, c_f) >= SPLIT_MAX_SIMILARITY:
            continue
        new_lab = _new_label()
        # Keep the larger gender group under the original label, move the other.
        move_female = sum(durs[i] for i in mal_idx) >= sum(durs[i] for i in fem_idx)
        for i in idxs:
            if i in fem_idx:
                is_fem = True
            elif i in mal_idx:
                is_fem = False
            elif has_emb[i] and c_m is not None and c_f is not None:
                is_fem = _cos(embs[i], c_f) > _cos(embs[i], c_m)
            else:
                is_fem = gender_logit[i] > 0.0
            if is_fem == move_female:
                labels[i] = new_lab

    # --- 3b. pull isolated opposite-gender units out of skewed clusters ------
    stats = _stats()
    cluster_gender = {lab: _gender_of(st["gender_score"]) for lab, st in stats.items()}
    split_targets: dict[tuple[str, int], str] = {}
    for i in range(n):
        g_unit = 1 if gender_logit[i] >= STRONG_GENDER_LOGIT else (
            -1 if gender_logit[i] <= -STRONG_GENDER_LOGIT else 0
        )
        g_cluster = cluster_gender.get(labels[i], 0)
        if g_unit == 0 or g_cluster == 0 or g_unit == g_cluster:
            continue
        cur_c = stats[labels[i]]["centroid"]
        cur_sim = _cos(embs[i], cur_c) if (has_emb[i] and cur_c is not None) else -1.0
        if cur_sim >= SPLIT_MAX_SIMILARITY:
            continue
        # If the self-trained timbre model contradicts the unit's pitch-driven
        # gender flip (e.g., excited/shouting man hitting high F0), keep it.
        if emb_logits is not None and has_emb[i]:
            if g_unit == 1 and emb_logits[i] <= 0.25:
                continue
            if g_unit == -1 and emb_logits[i] >= -0.25:
                continue
        best_label, best_sim = None, -1.0
        if has_emb[i]:
            for lab, st in stats.items():
                if lab == labels[i] or cluster_gender.get(lab, 0) != g_unit:
                    continue
                if st["centroid"] is None:
                    continue
                sim = _cos(embs[i], st["centroid"])
                if sim > best_sim:
                    best_label, best_sim = lab, sim
        # Never rip a unit out of a cluster when its embedding actually matches
        # its current cluster better than any opposite-gender cluster.
        if has_emb[i] and cur_c is not None and cur_sim >= 0.30 and cur_sim >= best_sim:
            continue
        if best_label is not None and best_sim >= JOIN_SIMILARITY and best_sim > cur_sim + 0.04:
            labels[i] = best_label
        elif best_label is None or best_sim < JOIN_SIMILARITY:
            if has_emb[i] and cur_c is not None and cur_sim >= 0.32:
                continue
            key = (labels[i], g_unit)
            if key not in split_targets:
                split_targets[key] = _new_label()
            labels[i] = split_targets[key]

    # --- 4. merge unambiguous same-speaker fragments first -------------------
    # High ERes2Net centroid similarity (>= 0.78) indicates the same physical
    # speaker even if one short fragment had a noisy/octave-doubled pitch.
    # Never let shared BGM merge strongly opposite-gender speakers unless
    # embeddings are nearly identical (>= 0.86).
    while True:
        stats = _stats()
        if len(stats) <= 1:
            break
        best_pair, best_sim = None, -2.0
        keys = sorted(stats)
        for ai in range(len(keys)):
            for bi in range(ai + 1, len(keys)):
                sa, sb = stats[keys[ai]], stats[keys[bi]]
                if sa["centroid"] is None or sb["centroid"] is None:
                    continue
                sim = _cos(sa["centroid"], sb["centroid"])
                ga = _gender_of(sa["gender_score"], strong=1.2)
                gb = _gender_of(sb["gender_score"], strong=1.2)
                if ga != 0 and gb != 0 and ga != gb and sim < OPPOSITE_GENDER_OVERRIDE_SIM:
                    continue
                if sim > best_sim:
                    best_pair, best_sim = (keys[ai], keys[bi]), sim
        if best_pair is None or best_sim < SAME_SPEAKER_SIMILARITY:
            break
        a_lab, b_lab = best_pair
        if stats[a_lab]["dur"] >= stats[b_lab]["dur"]:
            _merge(b_lab, a_lab)
        else:
            _merge(a_lab, b_lab)

    # --- 5. re-assign clear outliers (k-means style, gender-aware) -----------
    for _ in range(2):
        stats = _stats()
        moved = 0
        for i in range(n):
            if not has_emb[i] or durs[i] < UNIT_MIN_SECONDS:
                continue
            g_unit = 1 if gender_logit[i] >= STRONG_GENDER_LOGIT else (
                -1 if gender_logit[i] <= -STRONG_GENDER_LOGIT else 0
            )
            cur = labels[i]
            cur_c = stats[cur]["centroid"]
            cur_sim = _cos(embs[i], cur_c) if cur_c is not None else -1.0
            best_label, best_sim = cur, cur_sim
            for lab, st in stats.items():
                if lab == cur or st["centroid"] is None:
                    continue
                sim = _cos(embs[i], st["centroid"])
                g_lab = _gender_of(st["gender_score"])
                if (
                    sim < REASSIGN_UNCONDITIONAL_SIM
                    and g_unit != 0
                    and g_lab != 0
                    and g_lab != g_unit
                ):
                    continue
                if sim > best_sim:
                    best_label, best_sim = lab, sim
            margin = 0.10 if best_sim >= REASSIGN_UNCONDITIONAL_SIM else REASSIGN_MARGIN
            if (
                best_label != cur
                and best_sim >= JOIN_SIMILARITY
                and best_sim - cur_sim >= margin
            ):
                labels[i] = best_label
                moved += 1
        if moved == 0:
            break

    # --- 6. merge over-split speakers / fold tiny speakers -------------------
    total_speech_sec = float(np.sum(durs))
    # Scale the tiny-speaker threshold with clip length (1.0s on short clips, up
    # to 3.5s on multi-minute videos) so 1-line stray clusters don't linger.
    min_speaker_sec = min(3.5, max(MIN_SPEAKER_SECONDS, 0.03 * total_speech_sec))

    while True:
        stats = _stats()
        if len(stats) <= 1:
            break
        best_compat, best_compat_sim = None, -2.0
        best_any, best_any_sim = None, -2.0
        keys = sorted(stats)
        for ai in range(len(keys)):
            for bi in range(ai + 1, len(keys)):
                sa, sb = stats[keys[ai]], stats[keys[bi]]
                if sa["centroid"] is None or sb["centroid"] is None:
                    continue
                sim = _cos(sa["centroid"], sb["centroid"])
                if sim > best_any_sim:
                    best_any, best_any_sim = (keys[ai], keys[bi]), sim
                if _compatible(sa, sb) and sim > best_compat_sim:
                    best_compat, best_compat_sim = (keys[ai], keys[bi]), sim

        explicit_too_many = (
            num_speakers is not None and num_speakers > 0 and len(stats) > num_speakers
        )
        # In auto mode, also cap over-fragmented speakers (only merging
        # gender-compatible pairs so men and women are never combined).
        male_cnt = sum(1 for st in stats.values() if _gender_of(st["gender_score"]) == -1)
        fem_cnt = sum(1 for st in stats.values() if _gender_of(st["gender_score"]) == 1)
        auto_too_many = num_speakers is None and (
            len(stats) > MAX_AUTO_SPEAKERS
            or male_cnt > MAX_AUTO_PER_GENDER
            or fem_cnt > MAX_AUTO_PER_GENDER
        )
        if best_compat is not None and (
            best_compat_sim >= MERGE_SIMILARITY or explicit_too_many or auto_too_many
        ):
            a_lab, b_lab = best_compat
        elif explicit_too_many and best_any is not None:
            a_lab, b_lab = best_any
        else:
            break
        if stats[a_lab]["dur"] >= stats[b_lab]["dur"]:
            _merge(b_lab, a_lab)
        else:
            _merge(a_lab, b_lab)

    # Fold speakers with almost no speech into their most similar/nearby speaker.
    protected_cameos: set[str] = set()
    while True:
        stats = _stats()
        if len(stats) <= 1:
            break
        tiny = [
            lab
            for lab, st in stats.items()
            if st["dur"] < min_speaker_sec and lab not in protected_cameos
        ]
        if not tiny:
            break
        lab = min(tiny, key=lambda k: stats[k]["dur"])
        st = stats[lab]
        candidates = [k for k in stats if k != lab and _compatible(st, stats[k])]
        if not candidates:
            # Don't fold a real opposite-gender cameo (>= 1.0s, or >= 0.55s with
            # strong gender evidence) into the wrong gender.
            if st["dur"] >= MIN_SPEAKER_SECONDS or (
                st["dur"] >= CAMEO_MIN_SECONDS and abs(st["gender_score"]) >= 1.2
            ):
                protected_cameos.add(lab)
                continue
            candidates = [k for k in stats if k != lab]
        if st["centroid"] is not None:
            scored = [
                (_cos(st["centroid"], stats[k]["centroid"]), k)
                for k in candidates
                if stats[k]["centroid"] is not None
            ]
            target = max(scored)[1] if scored else candidates[0]
        else:
            idxs = [i for i in range(n) if labels[i] == lab]
            mid = 0.5 * (units[idxs[0]]["start"] + units[idxs[-1]]["end"])
            target = min(
                candidates,
                key=lambda k: min(
                    abs(0.5 * (units[i]["start"] + units[i]["end"]) - mid)
                    for i in range(n)
                    if labels[i] == k
                ),
            )
        _merge(lab, target)

    # --- 7. relabel, final speaker-level gender, rebuild turns ---------------
    stats = _stats()
    order: list[str] = []
    for i in sorted(range(n), key=lambda k: units[k]["start"]):
        if labels[i] not in order:
            order.append(labels[i])
    rename = {lab: f"SPEAKER_{idx:02d}" for idx, lab in enumerate(order)}

    # Pooled pitch per clean speaker + clean speaker-level timbre score.
    pooled_pitch: dict[str, float | None] = {}
    for lab in order:
        tracks = [f0_tracks[i] for i in range(n) if labels[i] == lab and f0_tracks[i].size]
        pooled_pitch[lab] = (
            _robust_pitch_from_track(np.concatenate(tracks)) if tracks else None
        )

    # Train a clean speaker-level gender direction if both genders have anchors.
    spk_timbre: dict[str, float] = {}
    fem_c = [
        stats[lab]["centroid"]
        for lab in order
        if stats[lab]["centroid"] is not None
        and pooled_pitch[lab] is not None
        and 180.0 <= pooled_pitch[lab] < 420.0
    ]
    mal_c = [
        stats[lab]["centroid"]
        for lab in order
        if stats[lab]["centroid"] is not None
        and pooled_pitch[lab] is not None
        and pooled_pitch[lab] <= 150.0
    ]
    if fem_c and mal_c:
        mu_f = _normalize(np.mean(fem_c, axis=0))
        mu_m = _normalize(np.mean(mal_c, axis=0))
        if mu_f is not None and mu_m is not None and _cos(mu_f, mu_m) <= 0.85:
            for lab in order:
                c = stats[lab]["centroid"]
                if c is not None:
                    diff = _cos(c, mu_f) - _cos(c, mu_m)
                    spk_timbre[lab] = float(np.clip(6.0 * diff, -3.0, 3.0))

    # Spectral/formant tie-breaker per speaker for borderline F0 (145-190 Hz).
    spk_spectral: dict[str, float] = {}
    for lab in order:
        pitch = pooled_pitch[lab]
        if pitch is not None and 138.0 <= pitch <= 198.0:
            segs_audio = [
                samples[
                    max(0, int(round(units[i]["start"] * sample_rate))) : min(
                        samples.size, int(round(units[i]["end"] * sample_rate))
                    )
                ]
                for i in range(n)
                if labels[i] == lab
            ]
            if segs_audio:
                joined = np.concatenate(segs_audio)
                if joined.size >= 1024:
                    spk_spectral[lab] = estimate_spectral_gender_score(
                        joined, sample_rate=sample_rate, clean_vocals=False
                    )

    speaker_gender: dict[str, str] = {}
    for lab in order:
        pitch = pooled_pitch[lab]
        p_logit = _pitch_gender_logit(pitch)
        t_logit = spk_timbre.get(lab, 0.0)
        s_logit = spk_spectral.get(lab, 0.0)
        # Timbre + spectral formants resolve borderline pitch (145-185 Hz)
        # without overturning a clear male (<135 Hz) or clear female (>200 Hz).
        combined = p_logit + 0.55 * t_logit + 0.35 * s_logit
        if abs(combined) >= 0.15:
            gender: str | None = "female" if combined > 0 else "male"
        else:
            gender = classify_gender_from_pitch(pitch)
        if gender is not None:
            speaker_gender[rename[lab]] = gender

    speaker_pitch: dict[str, float] = {
        rename[lab]: round(float(pooled_pitch[lab]), 1)
        for lab in order
        if pooled_pitch[lab] is not None
    }

    refined: list[dict[str, Any]] = []
    for i in range(n):
        spk = rename[labels[i]]
        unit = units[i]
        prev = refined[-1] if refined else None
        if (
            prev is not None
            and prev["speaker"] == spk
            and prev["_turn"] == unit["turn"]
            and abs(prev["end"] - unit["start"]) < 1e-6
        ):
            prev["end"] = unit["end"]
            continue
        refined.append(
            {"start": unit["start"], "end": unit["end"], "speaker": spk, "_turn": unit["turn"]}
        )

    out: list[dict[str, Any]] = []
    for turn in sorted(refined, key=lambda t: (t["start"], t["end"])):
        item: dict[str, Any] = {
            "start": round(float(turn["start"]), 3),
            "end": round(float(turn["end"]), 3),
            "speaker": turn["speaker"],
        }
        if turn["speaker"] in speaker_gender:
            item["gender"] = speaker_gender[turn["speaker"]]
        if turn["speaker"] in speaker_pitch:
            item["pitch_hz"] = speaker_pitch[turn["speaker"]]
        out.append(item)

    raw_count = len({str(t["speaker"]) for t in turns})
    summary = ", ".join(f"{spk}={g}" for spk, g in sorted(speaker_gender.items()))
    print(
        f"[diarize] Gender-aware refinement: {raw_count} raw speaker(s) -> "
        f"{len(order)} speaker(s) [{summary}]"
        f"{' (timbre model active)' if emb_logits is not None else ''}.",
        file=sys.stderr,
        flush=True,
    )
    return out


def try_load_local_embedder(
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> Any | None:
    """Return a callable ``embed(chunk) -> ndarray | None`` if the local ONNX model exists.

    Never downloads anything or raises; returns ``None`` if sherpa-onnx or the
    embedding ONNX file is unavailable.
    """
    emb_model = (
        models_dir / "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"
    )
    if not emb_model.is_file():
        return None
    try:
        extractor = _create_embedding_extractor(emb_model)
    except Exception:
        return None

    def _embed(chunk: np.ndarray) -> np.ndarray | None:
        if chunk.size < int(EMBED_MIN_SECONDS * 16000):
            return None
        stream = extractor.create_stream()
        stream.accept_waveform(16000, np.ascontiguousarray(chunk, dtype=np.float32))
        stream.input_finished()
        if not extractor.is_ready(stream):
            return None
        return _normalize(np.asarray(extractor.compute(stream), dtype=np.float32))

    return _embed


def refine_segment_speakers(
    audio_path: Path | None,
    segments: list[dict[str, Any]],
    speaker_turns: list[dict[str, Any]],
    *,
    samples: np.ndarray | None = None,
    embed_fn: Any = None,
    models_dir: Path = DEFAULT_MODELS_DIR,
    sample_rate: int = 16000,
    clean_vocals: bool = False,
) -> list[dict[str, Any]]:
    """Verify and fix per-segment speaker assignments after turn-overlap alignment.

    Catches three common failure modes of pure time-overlap assignment:
      1. Quiet/short lines missed by Pyannote VAD (weak or zero overlap -> fell
         back to nearest turn, often the previous opposite-gender speaker).
      2. Segments straddling a speaker-change boundary (mixed overlap).
      3. Individual lines whose vocal pitch + timbre strongly contradict their
         assigned speaker's gender while matching another speaker in the clip.
    """
    if not segments or not speaker_turns:
        return segments

    turn_genders = speaker_genders_from_turns(speaker_turns)
    all_speakers = sorted(
        {str(s.get("speaker") or "SPEAKER_00") for s in segments}
        | {str(t.get("speaker") or "SPEAKER_00") for t in speaker_turns}
    )
    if len(all_speakers) < 2:
        return segments

    if samples is None:
        if audio_path is None or not audio_path.is_file():
            return segments
        try:
            samples_arr = load_pcm16_mono_wav(audio_path, expected_rate=sample_rate)
        except Exception:
            return segments
    else:
        samples_arr = np.asarray(samples, dtype=np.float32)
    if samples_arr.size < 1024:
        return segments

    if embed_fn is None:
        embed_fn = try_load_local_embedder(models_dir=models_dir)

    # Measure per-segment turn overlap ratios, acoustic pitch/gender, and embeddings.
    seg_info: list[dict[str, Any]] = []
    for seg in segments:
        t_start = max(0.0, float(seg.get("start", 0.0)))
        t_end = max(t_start, float(seg.get("end", t_start)))
        dur = t_end - t_start
        assigned = str(seg.get("speaker") or "SPEAKER_00")

        overlap_by_spk: dict[str, float] = {}
        for turn in speaker_turns:
            ov = min(t_end, float(turn["end"])) - max(t_start, float(turn["start"]))
            if ov > 0.0:
                spk = str(turn["speaker"])
                overlap_by_spk[spk] = overlap_by_spk.get(spk, 0.0) + ov

        ov_sorted = sorted(overlap_by_spk.items(), key=lambda kv: kv[1], reverse=True)
        best_ov = ov_sorted[0][1] if ov_sorted else 0.0
        second_ov = ov_sorted[1][1] if len(ov_sorted) >= 2 else 0.0
        best_ratio = (best_ov / dur) if dur > 1e-6 else 0.0
        is_ambiguous_boundary = (best_ratio < 0.45) or (
            best_ov > 0.0 and second_ov >= 0.25 * best_ov
        )

        s_idx = max(0, int(round(t_start * sample_rate)))
        e_idx = min(samples_arr.size, int(round(t_end * sample_rate)))
        chunk = samples_arr[s_idx:e_idx] if e_idx > s_idx else np.zeros(0, dtype=np.float32)

        emb: np.ndarray | None = None
        if embed_fn is not None and chunk.size >= int(EMBED_MIN_SECONDS * sample_rate):
            try:
                raw_emb = embed_fn(chunk)
                if raw_emb is not None:
                    emb = _normalize(np.asarray(raw_emb, dtype=np.float32))
            except Exception:
                emb = None

        track = (
            _yin_f0_track(
                chunk,
                sample_rate=sample_rate,
                max_frames=max(40, int(max(dur, 0.5) * 40)),
            )
            if chunk.size >= 1024
            else np.zeros(0, dtype=np.float64)
        )
        pitch = _robust_pitch_from_track(track, min_frames=6) if track.size else None
        spec_score = (
            estimate_spectral_gender_score(
                chunk, sample_rate=sample_rate, clean_vocals=clean_vocals
            )
            if chunk.size >= 1024
            else 0.0
        )

        min_vframes = 12 if clean_vocals else 16
        seg_gender: str | None = None
        if pitch is not None and track.size >= min_vframes:
            if pitch <= 142.0 or (pitch <= 156.0 and spec_score <= -0.45):
                seg_gender = "male"
            elif pitch >= 198.0 or (pitch >= 182.0 and spec_score >= 0.45):
                seg_gender = "female"

        seg_info.append(
            {
                "assigned": assigned,
                "dur": dur,
                "best_ratio": best_ratio,
                "ambiguous": is_ambiguous_boundary,
                "emb": emb,
                "pitch": pitch,
                "voiced_frames": int(track.size),
                "gender": seg_gender,
            }
        )

    # Build clean per-speaker embedding centroids and fallback genders.
    centroids: dict[str, np.ndarray] = {}
    emb_accum: dict[str, list[tuple[float, np.ndarray]]] = {}
    pitch_accum: dict[str, list[float]] = {}
    for info in seg_info:
        spk = info["assigned"]
        if info["emb"] is not None and info["dur"] >= 0.45:
            weight = info["dur"] * (1.0 if info["best_ratio"] >= 0.6 else 0.35)
            emb_accum.setdefault(spk, []).append((weight, info["emb"]))
        if info["pitch"] is not None and info["best_ratio"] >= 0.5:
            pitch_accum.setdefault(spk, []).append(float(info["pitch"]))

    for spk, weighted in emb_accum.items():
        total = sum(w * v for w, v in weighted)
        normed = _normalize(total)
        if normed is not None:
            centroids[spk] = normed

    spk_genders = dict(turn_genders)
    for spk, vals in pitch_accum.items():
        if spk not in spk_genders and vals:
            g = classify_gender_from_pitch(float(np.median(vals)))
            if g is not None:
                spk_genders[spk] = g

    # Count how many segments confirm each speaker's gender so a pitch-only
    # heuristic never erases a speaker's sole segment on a clean turn overlap.
    spk_seg_counts: dict[str, int] = {}
    spk_gender_confirmations: dict[str, int] = {}
    for info in seg_info:
        spk = info["assigned"]
        spk_seg_counts[spk] = spk_seg_counts.get(spk, 0) + 1
        if info["gender"] is not None and info["gender"] == spk_genders.get(spk):
            spk_gender_confirmations[spk] = spk_gender_confirmations.get(spk, 0) + 1

    updated: list[dict[str, Any]] = []
    fixed = 0
    for seg, info in zip(segments, seg_info):
        cur = info["assigned"]
        cur_gender = spk_genders.get(cur)
        seg_gender = info["gender"]
        emb = info["emb"]
        gender_conflict = (
            seg_gender is not None
            and cur_gender is not None
            and seg_gender != cur_gender
        )
        chosen = cur

        if gender_conflict or info["ambiguous"]:
            cur_sim = (
                _cos(emb, centroids[cur])
                if (emb is not None and cur in centroids)
                else -1.0
            )
            # Strong same-speaker embedding protects against noisy pitch glitches.
            if not (gender_conflict and not info["ambiguous"] and cur_sim >= 0.72):
                candidates = [
                    spk
                    for spk in all_speakers
                    if spk != cur
                    and (
                        seg_gender is None
                        or spk_genders.get(spk) in (None, seg_gender)
                    )
                ]
                if gender_conflict:
                    # Only move into a speaker whose gender matches the segment.
                    candidates = [
                        spk
                        for spk in all_speakers
                        if spk != cur and spk_genders.get(spk) == seg_gender
                    ]

                if candidates and emb is not None:
                    scored = [
                        (_cos(emb, centroids[spk]), spk)
                        for spk in candidates
                        if spk in centroids
                    ]
                    if scored:
                        best_sim, best_spk = max(scored)
                        if gender_conflict:
                            if best_sim >= 0.36 and (
                                cur_sim < 0.62 or best_sim > cur_sim + 0.04
                            ):
                                chosen = best_spk
                        else:
                            # Ambiguous / missed turn boundary -> require clear margin.
                            if best_sim >= 0.44 and best_sim - cur_sim >= 0.08:
                                chosen = best_spk
                elif (
                    gender_conflict
                    and len(candidates) == 1
                    and info["voiced_frames"] >= 16
                    and (info["ambiguous"] or spk_gender_confirmations.get(cur, 0) >= 2)
                ):
                    # No embedding available, but either the turn boundary was
                    # ambiguous or `cur` is already confirmed by >=2 other lines
                    # of its own gender (never erase a speaker's sole segment).
                    chosen = candidates[0]

        if chosen != cur:
            fixed += 1
        updated.append({**seg, "speaker": chosen})

    # Pass 2: Viterbi temporal-continuity smoothing when ERes2Net embeddings are
    # available on >=50% of segments. Prevents mid-sentence A->B->A flip-flops
    # across tiny clause gaps (0.02-0.35s) while letting genuine speaker turns
    # switch cleanly whenever embeddings agree.
    n_segs = len(updated)
    emb_count = sum(1 for info in seg_info if info["emb"] is not None)
    if n_segs >= 4 and emb_count >= max(3, n_segs // 2) and len(centroids) >= 2:
        active_spks = [sp for sp in all_speakers if sp in centroids]
        if len(active_spks) >= 2:
            # Rebuild cleaner centroids excluding strong pitch/gender outliers.
            clean_cents: dict[str, np.ndarray] = {}
            for sp in active_spks:
                sp_g = spk_genders.get(sp)
                vecs = []
                for idx_s, info in enumerate(seg_info):
                    if updated[idx_s]["speaker"] != sp or info["emb"] is None:
                        continue
                    if info["dur"] < 0.40:
                        continue
                    p = info["pitch"]
                    if sp_g == "male" and p is not None and p >= 195.0 and info["voiced_frames"] >= 16:
                        continue
                    if sp_g == "female" and p is not None and p <= 140.0 and info["voiced_frames"] >= 16:
                        continue
                    w = info["dur"] * (1.2 if info["best_ratio"] >= 0.60 else 0.45)
                    vecs.append(w * info["emb"])
                normed = _normalize(sum(vecs)) if vecs else None
                clean_cents[sp] = normed if normed is not None else centroids[sp]

            fem_c = [clean_cents[sp] for sp in active_spks if spk_genders.get(sp) == "female"]
            mal_c = [clean_cents[sp] for sp in active_spks if spk_genders.get(sp) == "male"]
            mu_f = _normalize(np.mean(fem_c, axis=0)) if fem_c else None
            mu_m = _normalize(np.mean(mal_c, axis=0)) if mal_c else None
            has_gaxis = (
                mu_f is not None
                and mu_m is not None
                and _cos(mu_f, mu_m) <= 0.85
            )

            k_cnt = len(active_spks)
            emit = np.zeros((n_segs, k_cnt), dtype=np.float64)
            for idx_s, info in enumerate(seg_info):
                emb = info["emb"]
                p = info["pitch"]
                cur_spk = updated[idx_s]["speaker"]
                emb_g = (
                    (_cos(emb, mu_f) - _cos(emb, mu_m))
                    if (emb is not None and has_gaxis)
                    else 0.0
                )
                for k_idx, sp in enumerate(active_spks):
                    score = 0.0
                    if emb is not None:
                        score += 1.0 * _cos(emb, clean_cents[sp])
                    if sp == cur_spk and not info["ambiguous"]:
                        score += 0.14 * min(1.0, info["best_ratio"])
                    sp_g = spk_genders.get(sp)
                    if sp_g in ("male", "female"):
                        if has_gaxis and emb is not None:
                            score += 0.28 * (emb_g if sp_g == "female" else -emb_g)
                        if p is not None and info["voiced_frames"] >= 12:
                            if p <= 142.0 and (not has_gaxis or emb_g <= 0.10):
                                score += 0.12 if sp_g == "male" else -0.12
                            elif p >= 198.0 and (not has_gaxis or emb_g >= 0.05):
                                w_f = 0.12 if (not has_gaxis or emb_g >= 0.15) else 0.03
                                score += w_f if sp_g == "female" else -w_f
                    emit[idx_s, k_idx] = score

            dp = np.zeros((n_segs, k_cnt), dtype=np.float64)
            back = np.zeros((n_segs, k_cnt), dtype=np.int32)
            dp[0] = emit[0]
            for idx_s in range(1, n_segs):
                gap = max(
                    0.0,
                    float(updated[idx_s].get("start", 0.0))
                    - float(updated[idx_s - 1].get("end", 0.0)),
                )
                if gap <= 0.15:
                    stay = 0.14
                elif gap <= 0.45:
                    stay = 0.08
                elif gap <= 1.00:
                    stay = 0.03
                else:
                    stay = 0.0
                for k_idx in range(k_cnt):
                    cand = dp[idx_s - 1].copy()
                    cand[k_idx] += stay
                    best_prev = int(np.argmax(cand))
                    dp[idx_s, k_idx] = cand[best_prev] + emit[idx_s, k_idx]
                    back[idx_s, k_idx] = best_prev

            path = [0] * n_segs
            path[n_segs - 1] = int(np.argmax(dp[n_segs - 1]))
            for idx_s in range(n_segs - 2, -1, -1):
                path[idx_s] = int(back[idx_s + 1, path[idx_s + 1]])

            decoded_spks = [active_spks[k_idx] for k_idx in path]
            # Preserve speakers that had >=2 clean lines so Viterbi never wipes a cameo.
            prior_multi = {sp for sp, c in spk_seg_counts.items() if c >= 2}
            decoded_set = set(decoded_spks)
            if prior_multi.issubset(decoded_set) or len(decoded_set) >= len(active_spks) - 1:
                for idx_s, sp in enumerate(decoded_spks):
                    if updated[idx_s]["speaker"] != sp:
                        updated[idx_s] = {**updated[idx_s], "speaker": sp}
                        fixed += 1

    if fixed > 0:
        print(
            f"[diarize] Segment verification refined {fixed}/{len(segments)} segment(s).",
            file=sys.stderr,
            flush=True,
        )
    return updated
