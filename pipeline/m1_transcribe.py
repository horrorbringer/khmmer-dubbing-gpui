"""Milestone 1 CLI: video -> audio -> transcript.json."""

from __future__ import annotations

import argparse
import inspect
import json
import sys
import tempfile
from pathlib import Path

from pipeline.audio import extract_audio
from pipeline.diarize import (
    assign_speakers,
    classify_gender_from_pitch,
    detect_speaker_pitches,
    diarize_audio,
    refine_segment_speakers,
    speaker_genders_from_turns,
    speaker_pitches_from_turns,
)
from pipeline.transcribe import (
    ASR_BACKENDS,
    align_segments_to_speech_onset,
    normalize_asr_backend,
    resolve_asr_model,
    transcribe_audio,
)


def _transcribe_and_optionally_diarize(
    wav_path: Path,
    model_size: str | None,
    language: str | None,
    diarize: bool,
    num_speakers: int | None,
    asr_backend: str = "local",
    asr_base_url: str | None = None,
    diarize_wav_path: Path | None = None,
) -> dict[str, object]:
    """Run ASR transcription and optionally assign speaker labels."""
    resolved_backend = normalize_asr_backend(asr_backend)
    resolved_model = resolve_asr_model(resolved_backend, model_size)
    size_kb = wav_path.stat().st_size / 1024.0 if wav_path.is_file() else 0.0
    print(
        f"[m1] Audio ready ({size_kb:.0f} KB 16 kHz WAV). "
        f"Starting {resolved_backend} transcription ({resolved_model})...",
        file=sys.stderr,
        flush=True,
    )

    transcribe_kwargs: dict[str, object] = {
        "model_size": resolved_model,
        "language": language,
    }
    try:
        sig_params = inspect.signature(transcribe_audio).parameters
    except (TypeError, ValueError):
        sig_params = {}
    if "backend" in sig_params or resolved_backend != "local":
        transcribe_kwargs["backend"] = resolved_backend
    if ("base_url" in sig_params and asr_base_url) or asr_base_url is not None:
        transcribe_kwargs["base_url"] = asr_base_url

    speaker_wav = diarize_wav_path if (diarize_wav_path and diarize_wav_path.is_file()) else wav_path
    transcript = transcribe_audio(speaker_wav, **transcribe_kwargs)  # type: ignore[arg-type]
    if isinstance(transcript.get("segments"), list) and transcript["segments"]:
        try:
            transcript["segments"] = align_segments_to_speech_onset(
                transcript["segments"],
                speaker_wav,
                backend=resolved_backend,
            )
        except Exception:
            pass
    turn_genders: dict[str, str] = {}
    turn_pitches: dict[str, float] = {}
    if diarize:
        source_label = "isolated vocals" if speaker_wav != wav_path else "raw audio"
        print(
            f"[m1] Running speaker diarization (sherpa-onnx, {source_label})...",
            file=sys.stderr,
            flush=True,
        )
        diarize_kwargs: dict[str, object] = {"num_speakers": num_speakers}
        try:
            if "speech_regions" in inspect.signature(diarize_audio).parameters:
                speech_regions = [
                    (float(seg["start"]), float(seg["end"]))
                    for seg in transcript["segments"]
                    if float(seg.get("end", 0.0)) > float(seg.get("start", 0.0))
                ]
                if speech_regions:
                    diarize_kwargs["speech_regions"] = speech_regions
        except (TypeError, ValueError):
            pass
        turns = diarize_audio(speaker_wav, **diarize_kwargs)  # type: ignore[arg-type]
        turn_genders = speaker_genders_from_turns(turns)
        turn_pitches = speaker_pitches_from_turns(turns)
        transcript["segments"] = assign_speakers(transcript["segments"], turns)
        try:
            transcript["segments"] = refine_segment_speakers(
                speaker_wav,
                transcript["segments"],
                turns,
                clean_vocals=(speaker_wav != wav_path),
            )
        except Exception:
            pass
        # Compact speaker IDs if any turn-only speaker dropped out during alignment.
        seen_spks: list[str] = []
        for seg in transcript["segments"]:
            spk = str(seg.get("speaker") or "SPEAKER_00")
            if spk not in seen_spks:
                seen_spks.append(spk)
        if len(seen_spks) >= 2 and all(s.startswith("SPEAKER_") for s in seen_spks):
            expected = [f"SPEAKER_{i:02d}" for i in range(len(seen_spks))]
            if seen_spks != expected:
                remap = dict(zip(seen_spks, expected))
                for seg in transcript["segments"]:
                    seg["speaker"] = remap.get(str(seg.get("speaker")), seg["speaker"])
                turn_genders = {
                    remap[k]: v for k, v in turn_genders.items() if k in remap
                }
                turn_pitches = {
                    remap[k]: v for k, v in turn_pitches.items() if k in remap
                }
        transcript["diarized"] = True
        print(
            f"[m1] Speaker diarization complete ({len(turns)} turn(s)).",
            file=sys.stderr,
            flush=True,
        )

    used_speakers = {str(seg.get("speaker")) for seg in transcript["segments"]}
    # Reuse pitches already computed by gender-aware diarization when all speakers are covered
    # to avoid a redundant full-audio YIN pitch pass.
    if used_speakers and turn_pitches and used_speakers.issubset(turn_pitches.keys()):
        pitches = {spk: turn_pitches[spk] for spk in used_speakers}
    else:
        try:
            pitches = detect_speaker_pitches(speaker_wav, transcript["segments"])
        except Exception:
            pitches = dict(turn_pitches)
    speaker_genders: dict[str, str] = {}
    for spk, pitch_hz in pitches.items():
        gender = classify_gender_from_pitch(pitch_hz)
        if gender is not None:
            speaker_genders[spk] = gender
    # Prefer genders from gender-aware diarization (pitch + timbre evidence).
    for spk, gender in turn_genders.items():
        if spk in used_speakers:
            speaker_genders[spk] = gender
    if pitches:
        transcript["speaker_pitches"] = pitches
    if speaker_genders:
        transcript["speaker_genders"] = speaker_genders
        summary = ", ".join(
            f"{spk}={gender}"
            + (f" ({pitches[spk]:.0f} Hz)" if spk in pitches else "")
            for spk, gender in sorted(speaker_genders.items())
        )
        source = "pitch + timbre" if turn_genders else "F0 pitch"
        print(
            f"[m1] Detected voice gender ({source}): {summary}",
            file=sys.stderr,
            flush=True,
        )
    return transcript


def run_m1(
    video_path: Path,
    output_path: Path | None = None,
    audio_path: Path | None = None,
    model_size: str | None = None,
    language: str | None = None,
    keep_audio: bool = False,
    diarize: bool = False,
    num_speakers: int | None = None,
    asr_backend: str = "local",
    asr_base_url: str | None = None,
    isolate_vocals: bool = False,
) -> Path:
    """Extract audio from a video file and write transcript.json."""
    resolved_video = video_path.resolve()
    resolved_output = (
        output_path.resolve()
        if output_path is not None
        else resolved_video.with_name("transcript.json")
    )

    print(
        f"[m1] Extracting 16 kHz mono audio from {resolved_video.name}...",
        file=sys.stderr,
        flush=True,
    )

    def _run_on_wav(wav_path: Path) -> dict[str, object]:
        diarize_wav: Path | None = None
        if diarize and isolate_vocals:
            try:
                from pipeline.vocals import extract_vocals_16k_from_video

                print(
                    "[m1] Isolating clean vocals for higher-accuracy speaker diarization...",
                    file=sys.stderr,
                    flush=True,
                )
                diarize_wav = extract_vocals_16k_from_video(
                    resolved_video,
                    wav_path.with_name("vocals_16k.wav"),
                )
            except Exception as exc:
                print(
                    f"[m1] Vocal isolation skipped ({exc}); falling back to raw audio.",
                    file=sys.stderr,
                    flush=True,
                )
        return _transcribe_and_optionally_diarize(
            wav_path,
            model_size=model_size,
            language=language,
            diarize=diarize,
            num_speakers=num_speakers,
            asr_backend=asr_backend,
            asr_base_url=asr_base_url,
            diarize_wav_path=diarize_wav,
        )

    if audio_path is not None:
        wav_path = extract_audio(resolved_video, audio_path.resolve())
        transcript = _run_on_wav(wav_path)
    elif keep_audio:
        wav_path = extract_audio(resolved_video, resolved_video.with_suffix(".wav"))
        transcript = _run_on_wav(wav_path)
    else:
        with tempfile.TemporaryDirectory(prefix="khmer_dub_m1_") as tmp_dir:
            wav_path = extract_audio(resolved_video, Path(tmp_dir) / "audio.wav")
            transcript = _run_on_wav(wav_path)

    payload = {
        "source_video": str(resolved_video),
        **transcript,
    }
    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    resolved_output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return resolved_output


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the Milestone 1 CLI."""
    parser = argparse.ArgumentParser(
        prog="python -m pipeline.m1_transcribe",
        description="Extract audio from a video and transcribe it to transcript.json.",
    )
    parser.add_argument("video", type=Path, help="Path to the input video file.")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Path for output JSON (default: transcript.json next to the video).",
    )
    parser.add_argument(
        "--audio-out",
        type=Path,
        default=None,
        help="Optional path to save the extracted 16 kHz mono WAV file.",
    )
    parser.add_argument(
        "--asr-backend",
        default="local",
        choices=list(ASR_BACKENDS),
        help="ASR backend: local (faster-whisper), groq, openai, or gemini. Default: local.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="ASR model name/size (default: base for local, whisper-large-v3-turbo for groq, whisper-1 for openai, gemini-2.5-flash for gemini).",
    )
    parser.add_argument(
        "--asr-base-url",
        default=None,
        help="Optional base URL override for cloud ASR backends.",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Optional ISO language code (e.g. en, km). Auto-detected if omitted.",
    )
    parser.add_argument(
        "--keep-audio",
        action="store_true",
        help="Keep extracted WAV next to the video when --audio-out is not set.",
    )
    parser.add_argument(
        "--diarize",
        action="store_true",
        help="Detect speakers locally using sherpa-onnx and assign SPEAKER_XX labels.",
    )
    parser.add_argument(
        "--num-speakers",
        type=int,
        default=None,
        help="Optional exact speaker count for diarization (auto-detected if omitted).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for Milestone 1."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        out_path = run_m1(
            video_path=args.video,
            output_path=args.output,
            audio_path=args.audio_out,
            model_size=args.model,
            language=args.language,
            keep_audio=args.keep_audio,
            diarize=args.diarize,
            num_speakers=args.num_speakers,
            asr_backend=args.asr_backend,
            asr_base_url=args.asr_base_url,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    data = json.loads(out_path.read_text(encoding="utf-8"))
    print(
        f"Wrote {len(data['segments'])} segment(s) "
        f"[language={data.get('language')}, duration={data.get('duration')}s] "
        f"to {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
