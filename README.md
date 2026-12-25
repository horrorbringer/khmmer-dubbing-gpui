# Khmer Dub Studio (GPUI)

A lightweight, GPU-accelerated native desktop studio for dubbing foreign-language videos into natural Khmer audio — built with **Rust + GPUI (`gpui-kit`) + GStreamer** wrapping the local-first Python AI/ML pipeline (`pipeline/`).

## Why GPUI?

- **Lightweight & Fast**: Native Rust binary with zero WebView/Chromium/React/AntD bundle overhead and smooth 60–120 FPS Vulkan/Metal/DirectX rendering.
- **Native Media Engine**: Hardware-friendly GStreamer video playback rendered directly into GPUI GPU textures (`BGRA` zero-swizzle) with live WYSIWYG Khmer subtitle & blur/mask overlays.
- **Full Feature Parity**:
  - **M1–M4 Pipeline**: Local Whisper or Cloud ASR (Groq, OpenAI, Gemini), NLLB-200 / Google / MyMemory / LLM Context translation, Edge Neural / gTTS / MMS-TTS Khmer voices, FFmpeg audio mixing/ducking/vocal removal & subtitle burn-in.
  - **Script Studio**: Virtualized 120 FPS script list, inline Khmer editing with bundled **Kantumruy Pro** font, Undo/Redo, Find & Replace, speaker diarization & voice cast profiles, per-line speed/pitch tuning, timing overlap auto-fix, and `.kdub.json` project import/export.
  - **Interactive Waveform Timeline**: GPU-painted audio waveform, draggable/trimmable speaker-colored clips with magnetic snapping (`Alt` to unsnap), video Cut Parts trimming (`pipeline.trim`), batch TTS speed check, and full Mix Preview.
  - **Studio Tools**: Batch Folder Queue, Khmer Translation Glossary, 9:16 Vertical Short export, `.SRT`/`.VTT`/`.MP3`/`.WAV` export, Live Logs drawer, 5-tab Settings, and Runtime Setup Wizard.

## Prerequisites

- **Rust** (`cargo`)
- **GStreamer 1.0** runtime & dev libraries (`gstreamer`, `gst-plugins-base`, `gst-plugins-good`, `gst-plugins-bad` / `libav`) when building from source or running on Linux/macOS (Windows `-setup.exe` installers and `.zip` archives bundle GStreamer 1.0 runtime DLLs & plugins automatically)
- **FFmpeg** (and `ffprobe`) on `PATH`
- **Python 3.11–3.13** with `pip install -r requirements.txt` (or use the in-app **Setup Wizard**; during dev, a sibling `../khmer-dubbing/.venv` is also auto-detected)

## Run & Test

```bash
# Run in release mode (smooth, fast, lightweight)
cargo run --release

# Run Rust unit tests
cargo test

# Run Python pipeline tests
.venv/bin/python -m pytest -v
```

## Packaging & Distribution

### Arch Linux / Omarchy (AUR)
Once published to AUR as `khmer-dub-studio-bin`:

```bash
yay -S khmer-dub-studio-bin
```

To enable automatic AUR publishing on every GitHub Release tag (`v*`):
1. Register an AUR account and add an SSH key dedicated to CI.
2. Add the private key as `AUR_SSH_PRIVATE_KEY` in GitHub Repository **Settings → Secrets and variables → Actions** (optionally also `AUR_USERNAME` and `AUR_EMAIL`).
3. Every non-prerelease tag automatically renders `PKGBUILD` + `.SRCINFO` via `packaging/aur/render_aur.py` and pushes to `ssh://aur@aur.archlinux.org/khmer-dub-studio-bin.git`.
