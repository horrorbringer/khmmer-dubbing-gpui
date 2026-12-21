# SPEC: Khmer Video Dubbing Desktop App

## 1. Goal
Build a local-first desktop app that dubs a foreign-language video into natural Khmer audio. The pipeline must be proven end-to-end from the command line before building the desktop interface.

## 2. Core Pipeline (CLI First)
Each stage reads and writes explicit, inspectable files so every step can be tested independently on a 30–60 second clip:

1. **M1 — Video → Audio → Transcript**
   - Input: `video.mp4`
   - Process: Extract audio with FFmpeg, transcribe speech with timestamps (and speaker placeholders).
   - Output: `transcript.json` (`start`, `end`, `speaker`, `text`).
2. **M2 — Transcript → Khmer Translation**
   - Input: `transcript.json`
   - Process: Translate segments into natural spoken Khmer suited for dubbing duration.
   - Output: `translated_km.json` (`start`, `end`, `speaker`, `source_text`, `km_text`).
3. **M3 — Khmer Text → Khmer Speech (TTS)**
   - Input: `translated_km.json`
   - Process: Benchmark 2–3 candidate Khmer TTS models on the test clip, then generate per-segment Khmer speech audio aligned to segment timing.
   - Output: Segment `.wav` files + combined `dubbed_audio.wav`.
4. **M4 — Merge Dubbed Audio into Video**
   - Input: `video.mp4` + `dubbed_audio.wav`
   - Process: Mix/replace audio track and mux back into video with FFmpeg (optional background audio ducking).
   - Output: `dubbed_video.mp4`.

## 3. Desktop App & Later Milestones
- **M5 — Desktop UI**: Minimal desktop interface wrapping the working Python CLI (pick video, choose options, view progress/logs, preview and export output).
- **M6 — Advanced Features**: Multi-speaker mapping, voice cloning, transcript/timing editor, and packaged installers.

## 4. Tech Stack
- **AI / ML & Pipeline:** Python (transcription, translation, TTS, audio alignment) + FFmpeg.
- **Desktop UI:** React (TypeScript) inside Tauri.
- **Rust (Tauri backend):** Keep minimal—only file dialogs, launching Python/FFmpeg subprocesses, and streaming logs/status to the UI.
- **Fallback Stack:** Electron + React + Python if Tauri/Rust build or IPC issues create unnecessary friction.

## 5. Out of Scope (for Initial Build / M1–M5)
- Cloud SaaS backend, user accounts, or remote GPU hosting (local execution only).
- Real-time or live-stream dubbing.
- Full non-linear video editing (cuts, transitions, visual effects).
- Multi-speaker voice cloning and fine-grained timeline editing (deferred to M6).
- Signed OS installers and auto-updaters (deferred to M6).
- Automated approval of model licenses or voice-cloning consent policies (human decision required).

## 6. Verification Criteria
- M1–M4 must each have a reproducible CLI command and pass on a real 30–60 second test clip before M5 starts.
- Khmer translation and TTS quality must be reviewed by a Khmer speaker at M2 and M3 before committing to a model or building UI around it.
