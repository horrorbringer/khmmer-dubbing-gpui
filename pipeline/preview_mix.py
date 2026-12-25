"""Single-action CLI to render a fast audio-only dub mix preview WAV."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from pipeline.audio import get_wav_duration
from pipeline.m3_tts import run_m3
from pipeline.voice_match import delivery_source_kwargs
from pipeline.merge import has_audio_stream, mix_dub_audio_preview
from pipeline.tts import DEFAULT_EDGE_VOICE, DEFAULT_MMS_MODEL, TTS_BACKENDS
from pipeline.vocals import (
    extract_instrumental_from_video,
    get_cached_instrumental_path,
)


def render_mix_preview(
    video_path: Path,
    translated_json: Path,
    output_wav: Path,
    tts_backend: str = "edge",
    voice: str = DEFAULT_EDGE_VOICE,
    speaker_voices: dict[str, str] | None = None,
    mms_model: str = DEFAULT_MMS_MODEL,
    bg_volume: float = 0.0,
    duck: bool = False,
    remove_vocals: bool = False,
    dub_volume: float = 1.0,
    normalize_dub: bool = False,
    max_speed: float = 1.35,
    fit_gaps: bool = True,
    match_delivery: bool = True,
) -> dict[str, Any]:
    """Synthesize Khmer speech and mix optional background into a preview WAV."""
    resolved_video = video_path.resolve()
    resolved_json = translated_json.resolve()
    resolved_out = output_wav.resolve()

    if not resolved_video.is_file():
        raise FileNotFoundError(f"Input video not found: {resolved_video}")
    if not resolved_json.is_file():
        raise FileNotFoundError(f"Translated JSON file not found: {resolved_json}")

    cache_root = Path(tempfile.gettempdir()) / "khmer_dub_mix_cache"
    tts_cache_dir = cache_root / "tts_segments"
    vocals_cache_dir = cache_root / "vocals"
    tts_cache_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="khmer_mix_preview_") as tmp_dir:
        tmp = Path(tmp_dir)
        dubbed_wav = tmp / "dubbed_audio.wav"
        reports = run_m3(
            translated_path=resolved_json,
            output_wav_path=dubbed_wav,
            segments_dir=tmp / "tts_segments",
            backend=tts_backend,
            voice=voice,
            speaker_voices=speaker_voices,
            mms_model=mms_model,
            max_speed=max_speed,
            fit_gaps=fit_gaps,
            cache_dir=tts_cache_dir,
            **delivery_source_kwargs(resolved_video, match_delivery),
        )
        if not reports or reports[0].get("status") != "ok":
            raise RuntimeError(f"TTS stage failed: {reports}")

        bg_audio_path: Path | None = None
        if remove_vocals and bg_volume > 0.0 and has_audio_stream(resolved_video):
            cached_bg = get_cached_instrumental_path(
                resolved_video,
                cache_dir=vocals_cache_dir,
            )
            if not cached_bg.is_file() or cached_bg.stat().st_size <= 44:
                extract_instrumental_from_video(
                    video_path=resolved_video,
                    output_wav_path=cached_bg,
                )
            bg_audio_path = cached_bg

        mix_dub_audio_preview(
            video_path=resolved_video,
            dubbed_audio_path=dubbed_wav,
            output_wav_path=resolved_out,
            bg_volume=bg_volume,
            duck=duck,
            bg_audio_path=bg_audio_path,
            dub_volume=dub_volume,
            normalize_dub=normalize_dub,
        )

    return {
        "output_wav": str(resolved_out),
        "duration": round(get_wav_duration(resolved_out), 3),
        "segment_count": int(reports[0].get("segment_count", 0)),
        "cache_hits": int(reports[0].get("cache_hits", 0)),
        "max_drift_sec": float(reports[0].get("max_drift_sec", 0.0)),
        "tts_backend": tts_backend,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pipeline.preview_mix",
        description="Render a fast audio-only dub mix preview WAV without video re-encoding.",
    )
    parser.add_argument("--video", type=Path, required=True, help="Source video path.")
    parser.add_argument("--translated-json", type=Path, required=True, help="Translated JSON path.")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output preview WAV path.")
    parser.add_argument("--tts-backend", default="edge", choices=sorted(TTS_BACKENDS))
    parser.add_argument("--voice", default=DEFAULT_EDGE_VOICE)
    parser.add_argument("--speaker-voices", default=None)
    parser.add_argument("--mms-model", default=DEFAULT_MMS_MODEL)
    parser.add_argument("--bg-volume", type=float, default=0.0)
    parser.add_argument("--duck", action="store_true")
    parser.add_argument("--remove-vocals", action="store_true")
    parser.add_argument("--dub-volume", type=float, default=1.0)
    parser.add_argument("--normalize-dub", action="store_true")
    parser.add_argument("--max-speed", type=float, default=1.35)
    parser.add_argument(
        "--fit-gaps",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--match-delivery",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    speaker_voices = json.loads(args.speaker_voices) if args.speaker_voices else None
    if speaker_voices is not None and not isinstance(speaker_voices, dict):
        raise ValueError("--speaker-voices must be a JSON object")

    report = render_mix_preview(
        video_path=args.video,
        translated_json=args.translated_json,
        output_wav=args.output,
        tts_backend=args.tts_backend,
        voice=args.voice,
        speaker_voices=speaker_voices,
        mms_model=args.mms_model,
        bg_volume=args.bg_volume,
        duck=args.duck,
        remove_vocals=args.remove_vocals,
        dub_volume=args.dub_volume,
        normalize_dub=args.normalize_dub,
        max_speed=args.max_speed,
        fit_gaps=args.fit_gaps,
        match_delivery=args.match_delivery,
    )
    if args.json:
        print(json.dumps(report, ensure_ascii=False))
    else:
        print(f"Audio mix preview ({report['duration']}s) -> {report['output_wav']}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # pragma: no cover
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
