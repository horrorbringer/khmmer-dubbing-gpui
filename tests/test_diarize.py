"""Tests for automatic speaker diarization (pipeline.diarize)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pipeline import audio, diarize, m1_transcribe


def test_assign_speakers_overlap_and_nearest_fallback() -> None:
    transcript = [
        {"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00", "text": "First"},
        {"start": 2.2, "end": 4.0, "speaker": "SPEAKER_00", "text": "Second"},
        {"start": 6.0, "end": 7.0, "speaker": "SPEAKER_00", "text": "Gap"},
    ]
    turns = [
        {"start": 0.0, "end": 1.8, "speaker": "SPEAKER_00"},
        {"start": 2.0, "end": 4.5, "speaker": "SPEAKER_01"},
        {"start": 5.5, "end": 5.8, "speaker": "SPEAKER_01"},
    ]

    assigned = diarize.assign_speakers(transcript, turns)
    assert [seg["speaker"] for seg in assigned] == [
        "SPEAKER_00",
        "SPEAKER_01",
        "SPEAKER_01",
    ]


def test_assign_speakers_empty_turns_preserves_defaults() -> None:
    transcript = [{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00", "text": "Hi"}]
    assigned = diarize.assign_speakers(transcript, [])
    assert assigned == transcript


def test_diarize_audio_formats_sorted_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wav_path = tmp_path / "audio.wav"
    audio.write_pcm16_mono_wav(
        np.zeros(16000, dtype=np.int16), wav_path, sample_rate=16000
    )

    seg_model = tmp_path / "seg.onnx"
    emb_model = tmp_path / "emb.onnx"
    seg_model.write_bytes(b"seg")
    emb_model.write_bytes(b"emb")

    class FakeResult:
        def sort_by_start_time(self) -> list[SimpleNamespace]:
            return [
                SimpleNamespace(start=0.1, end=1.2, speaker=0),
                SimpleNamespace(start=1.3, end=2.4, speaker=1),
            ]

    class FakeDiarizer:
        def process(self, samples: np.ndarray) -> FakeResult:
            assert samples.dtype == np.float32
            return FakeResult()

    monkeypatch.setattr(
        diarize, "ensure_diarization_models", lambda **_kwargs: (seg_model, emb_model)
    )
    monkeypatch.setattr(diarize, "_create_diarizer", lambda **_kwargs: FakeDiarizer())

    turns = diarize.diarize_audio(wav_path, num_speakers=2, refine=False)
    assert turns == [
        {"start": 0.1, "end": 1.2, "speaker": "SPEAKER_00"},
        {"start": 1.3, "end": 2.4, "speaker": "SPEAKER_01"},
    ]

    # Refinement must never break diarization: if the embedding extractor cannot
    # be created, raw turns are returned unchanged.
    def _boom(_model: Path) -> None:
        raise RuntimeError("no embedding model")

    monkeypatch.setattr(diarize, "_create_embedding_extractor", _boom)
    assert diarize.diarize_audio(wav_path, num_speakers=2) == turns


SR = 16000


def _voice(f0: float, seconds: float, sr: int = SR) -> np.ndarray:
    """Harmonic-rich synthetic 'voice' with a slight vibrato."""
    t = np.arange(int(seconds * sr), dtype=np.float64) / sr
    f = f0 * (1.0 + 0.02 * np.sin(2 * np.pi * 5.0 * t))
    phase = 2 * np.pi * np.cumsum(f) / sr
    wave = sum((0.5 / k) * np.sin(k * phase) for k in range(1, 6))
    return (0.6 * wave / np.max(np.abs(wave))).astype(np.float32)


def _fake_embed(chunk: np.ndarray) -> np.ndarray:
    """Fake speaker embedding: identity is derived from the chunk's pitch."""
    pitch = diarize.estimate_pitch_hz(chunk) or 0.0
    vec = np.zeros(8, dtype=np.float32)
    if pitch < 130:
        vec[0] = 1.0  # deep male
    elif pitch < 165:
        vec[1] = 1.0  # higher male
    elif pitch < 230:
        vec[2] = 1.0  # female
    else:
        vec[3] = 1.0  # higher female
    vec += 0.05
    return vec


def test_estimate_pitch_hz_tracks_whole_signal_not_only_start() -> None:
    # 20 s of a 110 Hz voice followed by 20 s of 220 Hz: the old estimator only
    # looked at the first 15 s; the robust tracker must see both halves.
    male = _voice(110.0, 20.0)
    assert 100 < (diarize.estimate_pitch_hz(male) or 0) < 120
    female = _voice(220.0, 3.0)
    assert 200 < (diarize.estimate_pitch_hz(female) or 0) < 240
    track = diarize._yin_f0_track(np.concatenate([male, _voice(220.0, 20.0)]))
    assert (track > 180).sum() > 100 and (track < 140).sum() > 100


def test_robust_pitch_folds_octave_errors() -> None:
    track = np.array([120.0] * 30 + [240.0] * 8 + [60.5] * 5)
    assert abs((diarize._robust_pitch_from_track(track) or 0) - 120.0) < 2.0


def test_refine_splits_mixed_gender_cluster() -> None:
    # Diarizer wrongly merged a man (0-4 s, 8-12 s) and a woman (4-8 s) into one speaker.
    audio = np.concatenate([_voice(110.0, 4.0), _voice(210.0, 4.0), _voice(112.0, 4.0)])
    turns = [{"start": 0.0, "end": 12.0, "speaker": "SPEAKER_03"}]
    refined = diarize.refine_speaker_turns(audio, turns, embed_fn=_fake_embed)

    assert [(t["start"], t["end"], t["speaker"]) for t in refined] == [
        (0.0, 4.0, "SPEAKER_00"),
        (4.0, 8.0, "SPEAKER_01"),
        (8.0, 12.0, "SPEAKER_00"),
    ]
    assert diarize.speaker_genders_from_turns(refined) == {
        "SPEAKER_00": "male",
        "SPEAKER_01": "female",
    }


def test_refine_moves_woman_line_into_existing_female_speaker() -> None:
    # A woman's line (6-8 s) was put in the man's cluster; it must join the woman.
    audio = np.concatenate(
        [_voice(110.0, 4.0), _voice(210.0, 2.0), _voice(212.0, 2.0), _voice(108.0, 4.0)]
    )
    turns = [
        {"start": 0.0, "end": 4.0, "speaker": "SPEAKER_00"},
        {"start": 4.0, "end": 6.0, "speaker": "SPEAKER_01"},
        {"start": 6.0, "end": 8.0, "speaker": "SPEAKER_00"},
        {"start": 8.0, "end": 12.0, "speaker": "SPEAKER_00"},
    ]
    refined = diarize.refine_speaker_turns(audio, turns, embed_fn=_fake_embed)
    by_time = {(t["start"], t["end"]): t["speaker"] for t in refined}
    assert by_time[(4.0, 6.0)] == by_time[(6.0, 8.0)] == "SPEAKER_01"
    assert by_time[(0.0, 4.0)] == by_time[(8.0, 12.0)] == "SPEAKER_00"
    assert {t["gender"] for t in refined if t["speaker"] == "SPEAKER_01"} == {"female"}


def test_refine_merges_over_split_same_voice_and_respects_count() -> None:
    audio = np.concatenate([_voice(110.0, 3.0), _voice(111.0, 3.0), _voice(210.0, 3.0)])
    turns = [
        {"start": 0.0, "end": 3.0, "speaker": "SPEAKER_00"},
        {"start": 3.0, "end": 6.0, "speaker": "SPEAKER_01"},  # same man, over-split
        {"start": 6.0, "end": 9.0, "speaker": "SPEAKER_02"},
    ]
    refined = diarize.refine_speaker_turns(audio, turns, embed_fn=_fake_embed)
    assert [t["speaker"] for t in refined] == ["SPEAKER_00", "SPEAKER_00", "SPEAKER_01"]

    # Different male voices are never merged with the woman, even when forced.
    audio2 = np.concatenate([_voice(105.0, 3.0), _voice(150.0, 3.0), _voice(215.0, 3.0)])
    refined2 = diarize.refine_speaker_turns(audio2, turns, embed_fn=_fake_embed, num_speakers=2)
    assert [t["speaker"] for t in refined2] == ["SPEAKER_00", "SPEAKER_00", "SPEAKER_01"]
    assert diarize.speaker_genders_from_turns(refined2) == {
        "SPEAKER_00": "male",
        "SPEAKER_01": "female",
    }


def test_refine_splits_50_50_mixed_gender_cluster() -> None:
    # Even when a single raw cluster has equal amounts of male and female speech
    # (so its average gender score is near 0), refinement must split them cleanly.
    audio = np.concatenate([_voice(115.0, 4.0), _voice(215.0, 4.0)])
    turns = [{"start": 0.0, "end": 8.0, "speaker": "SPEAKER_00"}]
    refined = diarize.refine_speaker_turns(audio, turns, embed_fn=_fake_embed)
    assert [(t["start"], t["end"], t["speaker"]) for t in refined] == [
        (0.0, 4.0, "SPEAKER_00"),
        (4.0, 8.0, "SPEAKER_01"),
    ]
    assert diarize.speaker_genders_from_turns(refined) == {
        "SPEAKER_00": "male",
        "SPEAKER_01": "female",
    }


def test_refine_caps_over_segmented_auto_speakers_without_mixing_genders() -> None:
    # Simulate a noisy drama where raw diarization explodes into 12 separate
    # speaker IDs (6 male + 6 female). Auto mode must consolidate them to <= 6
    # clean speakers and never merge male with female.
    rng = np.random.default_rng(7)
    chunks: list[np.ndarray] = []
    turns: list[dict[str, object]] = []
    t = 0.0
    for idx in range(12):
        is_fem = idx % 2 == 1
        f0 = (205.0 + (idx % 3) * 10.0) if is_fem else (112.0 + (idx % 3) * 8.0)
        chunks.append(_voice(f0, 4.0))
        turns.append({"start": t, "end": t + 4.0, "speaker": f"SPEAKER_{idx:02d}"})
        t += 4.0
    audio_sig = np.concatenate(chunks)

    # Distinct-ish embeddings per raw ID, separated by gender subspace.
    male_base = np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    fem_base = np.array([0, 1, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    per_turn_noise = [rng.normal(0, 0.35, size=8).astype(np.float32) for _ in range(12)]

    def _noisy_embed(chunk: np.ndarray) -> np.ndarray:
        pitch = diarize.estimate_pitch_hz(chunk) or 150.0
        base = fem_base if pitch >= 165 else male_base
        slot = int(abs(pitch * 10)) % 12
        return base + per_turn_noise[slot]

    refined = diarize.refine_speaker_turns(audio_sig, turns, embed_fn=_noisy_embed)
    speakers = sorted({t["speaker"] for t in refined})
    genders = diarize.speaker_genders_from_turns(refined)
    assert len(speakers) <= diarize.MAX_AUTO_SPEAKERS
    assert "male" in genders.values() and "female" in genders.values()
    # Every original 4s male block must be assigned a male speaker, and female -> female.
    for idx in range(12):
        mid = idx * 4.0 + 2.0
        matched = [t for t in refined if t["start"] <= mid <= t["end"]]
        assert matched
        expected_gender = "female" if idx % 2 == 1 else "male"
        assert matched[0]["gender"] == expected_gender


def test_m1_cli_diarize_flag_assigns_speakers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "clip.mp4"
    out_json = tmp_path / "transcript.json"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=160x120:d=1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(video),
        ],
        check=True,
        capture_output=True,
    )

    monkeypatch.setattr(
        m1_transcribe,
        "transcribe_audio",
        lambda *_args, **_kwargs: {
            "language": "en",
            "language_probability": 0.99,
            "duration": 1.0,
            "model": "base",
            "segments": [
                {"start": 0.0, "end": 0.4, "speaker": "SPEAKER_00", "text": "Hi"},
                {"start": 0.5, "end": 1.0, "speaker": "SPEAKER_00", "text": "Hello"},
            ],
        },
    )
    monkeypatch.setattr(
        m1_transcribe,
        "diarize_audio",
        lambda *_args, num_speakers=None, **_kwargs: [
            {"start": 0.0, "end": 0.45, "speaker": "SPEAKER_00", "gender": "male"},
            {"start": 0.45, "end": 1.0, "speaker": "SPEAKER_01", "gender": "female"},
        ],
    )

    assert m1_transcribe.main([str(video), "-o", str(out_json), "--diarize"]) == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["diarized"] is True
    assert [s["speaker"] for s in payload["segments"]] == [
        "SPEAKER_00",
        "SPEAKER_01",
    ]
    # Genders from gender-aware diarization win over the raw 440 Hz pitch guess.
    assert payload["speaker_genders"] == {"SPEAKER_00": "male", "SPEAKER_01": "female"}


def test_detect_speaker_genders_from_pitch(tmp_path: Path) -> None:
    import numpy as np
    from pipeline import audio

    sr = 16000
    t_male = np.arange(sr, dtype=np.float32) / sr
    t_female = np.arange(sr, dtype=np.float32) / sr
    male_wave = 0.4 * np.sin(2 * np.pi * 115.0 * t_male) + 0.25 * np.sin(
        2 * np.pi * 230.0 * t_male
    )
    female_wave = 0.4 * np.sin(2 * np.pi * 220.0 * t_female) + 0.25 * np.sin(
        2 * np.pi * 440.0 * t_female
    )
    wav_path = tmp_path / "two_genders.wav"
    audio.write_pcm16_mono_wav(
        np.concatenate([male_wave, female_wave]), wav_path, sample_rate=sr
    )

    genders = diarize.detect_speaker_genders(
        wav_path,
        [
            {"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00"},
            {"start": 1.0, "end": 2.0, "speaker": "SPEAKER_01"},
        ],
    )
    assert genders == {"SPEAKER_00": "male", "SPEAKER_01": "female"}
    assert diarize.classify_gender_from_pitch(None) is None


def test_yin_prevents_male_octave_doubling_and_tracks_high_female() -> None:
    sr = 16000
    t = np.arange(int(1.5 * sr), dtype=np.float64) / sr

    # Compressed/high-passed male voice: weak 112 Hz fundamental + dominant 224 Hz 2nd harmonic.
    weak_f0_male = (
        0.22 * np.sin(2 * np.pi * 112.0 * t)
        + 1.00 * np.sin(2 * np.pi * 224.0 * t)
        + 0.45 * np.sin(2 * np.pi * 336.0 * t)
        + 0.25 * np.sin(2 * np.pi * 448.0 * t)
    ).astype(np.float32)
    weak_f0_male /= np.max(np.abs(weak_f0_male))
    male_hz = diarize.estimate_pitch_hz(weak_f0_male, sample_rate=sr)
    assert male_hz is not None
    assert 102.0 <= male_hz <= 122.0
    assert diarize.classify_gender_from_pitch(male_hz) == "male"

    # High-pitched anime/donghua female voice (~380 Hz) stays female (not halved to male).
    high_fem = _voice(380.0, 1.5, sr=sr)
    fem_hz = diarize.estimate_pitch_hz(high_fem, sample_rate=sr)
    assert fem_hz is not None
    assert 360.0 <= fem_hz <= 400.0
    assert diarize.classify_gender_from_pitch(fem_hz) == "female"

    # Female voice over strong 45 Hz sub-bass BGM rumble still tracks ~220 Hz.
    fem_with_subbass = _voice(220.0, 1.5, sr=sr) + (
        0.55 * np.sin(2 * np.pi * 45.0 * t)
    ).astype(np.float32)
    sub_hz = diarize.estimate_pitch_hz(fem_with_subbass, sample_rate=sr)
    assert sub_hz is not None
    assert 205.0 <= sub_hz <= 235.0

    # Female voice over loud 95 Hz drama BGM bassline still stays female (~245 Hz),
    # not dragged down to 95 Hz male pitch.
    fem_with_bgm_bass = _voice(245.0, 1.5, sr=sr) + (
        0.95 * np.sin(2 * np.pi * 95.0 * t)
    ).astype(np.float32)
    bgm_hz = diarize.estimate_pitch_hz(fem_with_bgm_bass, sample_rate=sr)
    assert bgm_hz is not None
    assert 230.0 <= bgm_hz <= 260.0
    assert diarize.classify_gender_from_pitch(bgm_hz) == "female"


def test_refine_segment_speakers_fixes_missed_turn_and_wrong_gender_line() -> None:
    # 5 lines: 0,1,3 are Male (112 Hz); line 2 (missed turn) & line 4 are Female (220 Hz).
    audio_sig = np.concatenate(
        [
            _voice(112.0, 1.5),  # 0.0 - 1.5 (SPEAKER_00 male)
            _voice(114.0, 1.5),  # 1.5 - 3.0 (SPEAKER_00 male)
            _voice(222.0, 1.5),  # 3.0 - 4.5 (female line missed by Pyannote -> assigned SPEAKER_00!)
            _voice(110.0, 1.5),  # 4.5 - 6.0 (SPEAKER_00 male)
            _voice(218.0, 1.5),  # 6.0 - 7.5 (SPEAKER_01 female)
        ]
    )
    turns = [
        {"start": 0.0, "end": 3.0, "speaker": "SPEAKER_00", "gender": "male"},
        {"start": 4.5, "end": 6.0, "speaker": "SPEAKER_00", "gender": "male"},
        {"start": 6.0, "end": 7.5, "speaker": "SPEAKER_01", "gender": "female"},
    ]
    segments = [
        {"start": 0.0, "end": 1.5, "speaker": "SPEAKER_00", "text": "m1"},
        {"start": 1.5, "end": 3.0, "speaker": "SPEAKER_00", "text": "m2"},
        {"start": 3.0, "end": 4.5, "speaker": "SPEAKER_00", "text": "f_missed"},
        {"start": 4.5, "end": 6.0, "speaker": "SPEAKER_00", "text": "m3"},
        {"start": 6.0, "end": 7.5, "speaker": "SPEAKER_01", "text": "f1"},
    ]
    fixed = diarize.refine_segment_speakers(
        None,
        segments,
        turns,
        samples=audio_sig,
        embed_fn=_fake_embed,
        clean_vocals=True,
    )
    assert [s["speaker"] for s in fixed] == [
        "SPEAKER_00",
        "SPEAKER_00",
        "SPEAKER_01",
        "SPEAKER_00",
        "SPEAKER_01",
    ]


def test_refine_merges_same_gender_emotional_mood_split() -> None:
    # Same female speaker in calm (245 Hz) vs excited (305 Hz) scenes with
    # realistic emotional-shift cosine similarity (~0.50) should merge into one
    # consistent speaker instead of switching between two voices mid-episode.
    audio_sig = np.concatenate([_voice(245.0, 3.0), _voice(305.0, 3.0), _voice(110.0, 3.0)])
    turns = [
        {"start": 0.0, "end": 3.0, "speaker": "SPEAKER_00"},
        {"start": 3.0, "end": 6.0, "speaker": "SPEAKER_01"},
        {"start": 6.0, "end": 9.0, "speaker": "SPEAKER_02"},
    ]

    def _mood_embed(chunk: np.ndarray) -> np.ndarray:
        p = diarize.estimate_pitch_hz(chunk) or 150.0
        if p < 165.0:
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        if p < 275.0:
            # Calm female
            return np.array([0.0, 0.85, 0.52, 0.0], dtype=np.float32)
        # Excited same female: cos with calm female ~= 0.52 (>= 0.45 merge threshold)
        return np.array([0.0, 0.62, 0.0, 0.78], dtype=np.float32)

    refined = diarize.refine_speaker_turns(audio_sig, turns, embed_fn=_mood_embed)
    assert [t["speaker"] for t in refined] == ["SPEAKER_00", "SPEAKER_00", "SPEAKER_01"]
    assert diarize.speaker_genders_from_turns(refined) == {
        "SPEAKER_00": "female",
        "SPEAKER_01": "male",
    }
