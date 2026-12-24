"""Download static FFmpeg + FFprobe binaries into the persistent app runtime directory."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import stat
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

_USER_AGENT = "khmer-dub-studio-bootstrap"


def _download_file(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    part = dest.with_name(f"{dest.name}.part")
    with urllib.request.urlopen(req, timeout=180.0) as resp:
        with part.open("wb") as fh:
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                fh.write(chunk)
    part.replace(dest)


def _install_unix_binaries(dest_dir: Path, os_tag: str, arch_tag: str) -> None:
    tmp_dir = Path(tempfile.mkdtemp(prefix="khmer_dub_ffmpeg_"))
    try:
        for tool in ("ffmpeg", "ffprobe"):
            url = f"https://ffmpeg.martin-riedl.de/redirect/latest/{os_tag}/{arch_tag}/release/{tool}.zip"
            zip_path = tmp_dir / f"{tool}.zip"
            print(f"Downloading static {tool} ({os_tag}/{arch_tag})...", flush=True)
            _download_file(url, zip_path)
            with zipfile.ZipFile(zip_path, "r") as zf:
                extracted = False
                for member in zf.infolist():
                    if member.is_dir():
                        continue
                    if Path(member.filename).name == tool:
                        out_bin = dest_dir / tool
                        with zf.open(member, "r") as src, out_bin.open("wb") as dst:
                            shutil.copyfileobj(src, dst)
                        mode = out_bin.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
                        os.chmod(out_bin, mode)
                        extracted = True
                        break
                if not extracted:
                    raise RuntimeError(f"Downloaded archive did not contain {tool}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _install_windows_binaries(dest_dir: Path, arch_tag: str) -> None:
    api_url = "https://api.github.com/repos/BtbN/FFmpeg-Builds/releases?per_page=1"
    req = urllib.request.Request(
        api_url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": _USER_AGENT,
        },
    )
    print(f"Querying latest static FFmpeg build for Windows ({arch_tag})...", flush=True)
    with urllib.request.urlopen(req, timeout=30.0) as resp:
        releases = json.loads(resp.read().decode("utf-8"))
    if not releases:
        raise RuntimeError("No FFmpeg releases returned from BtbN/FFmpeg-Builds")

    win_suffix = "-winarm64-gpl.zip" if arch_tag == "arm64" else "-win64-gpl.zip"
    asset_url = ""
    for asset in releases[0].get("assets", []):
        name = str(asset.get("name", ""))
        if name.endswith(win_suffix) and "shared" not in name:
            asset_url = str(asset.get("browser_download_url", ""))
            break
    if not asset_url:
        raise RuntimeError(f"Could not find Windows FFmpeg asset matching *{win_suffix}")

    tmp_dir = Path(tempfile.mkdtemp(prefix="khmer_dub_ffmpeg_"))
    try:
        zip_path = tmp_dir / "ffmpeg.zip"
        print("Downloading static FFmpeg + FFprobe archive...", flush=True)
        _download_file(asset_url, zip_path)
        found: set[str] = set()
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                base = Path(member.filename).name.lower()
                if base in {"ffmpeg.exe", "ffprobe.exe"}:
                    out_bin = dest_dir / base
                    with zf.open(member, "r") as src, out_bin.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    found.add(base)
        if not {"ffmpeg.exe", "ffprobe.exe"}.issubset(found):
            raise RuntimeError("Downloaded Windows FFmpeg archive missed ffmpeg.exe or ffprobe.exe")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def install_ffmpeg(dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    machine = platform.machine().lower()
    arch_tag = "arm64" if machine in {"arm64", "aarch64"} else "amd64"

    if sys.platform.startswith("win"):
        _install_windows_binaries(dest_dir, arch_tag)
    elif sys.platform == "darwin":
        _install_unix_binaries(dest_dir, "macos", arch_tag)
    else:
        _install_unix_binaries(dest_dir, "linux", arch_tag)

    print(f"Installed FFmpeg + FFprobe to {dest_dir}", flush=True)
    return dest_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Install static FFmpeg + FFprobe into runtime dir.")
    parser.add_argument("--dest", required=True, help="Target bin directory for ffmpeg/ffprobe")
    args = parser.parse_args(argv)
    install_ffmpeg(Path(args.dest))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # pragma: no cover
        print(f"FFmpeg install error: {exc}", file=sys.stderr)
        raise SystemExit(1)
