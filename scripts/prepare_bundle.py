"""Stage standalone Windows embeddable Python + site-packages + FFmpeg for Tauri bundling."""

from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import requests

PYTHON_EMBED_VERSION = "3.12.3"
PYTHON_EMBED_URL = (
    f"https://www.python.org/ftp/python/{PYTHON_EMBED_VERSION}/"
    f"python-{PYTHON_EMBED_VERSION}-embed-amd64.zip"
)

SKIP_TOP_LEVEL = {
    "pip",
    "pytest",
    "_pytest",
    "pluggy",
    "iniconfig",
    "setuptools",
    "__pycache__",
}


def _ignore_patterns(_dir: str, names: list[str]) -> set[str]:
    ignored: set[str] = set()
    for name in names:
        if name == "__pycache__" or name.endswith((".pyc", ".pyo", ".pdb")):
            ignored.add(name)
    return ignored


def _stage_python(root: Path, runtime_dir: Path) -> Path:
    py_dir = runtime_dir / "python"
    if py_dir.exists():
        shutil.rmtree(py_dir)
    py_dir.mkdir(parents=True, exist_ok=True)

    zip_path = runtime_dir / f"python-{PYTHON_EMBED_VERSION}-embed-amd64.zip"
    if not zip_path.is_file():
        print(f"Downloading {PYTHON_EMBED_URL}...")
        with requests.get(PYTHON_EMBED_URL, stream=True, timeout=120) as resp:
            resp.raise_for_status()
            with zip_path.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        fh.write(chunk)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(py_dir)
    zip_path.unlink(missing_ok=True)

    # Allow embedded Python to resolve Lib\site-packages and the bundled pipeline root.
    pth_file = py_dir / "python312._pth"
    pth_file.write_text(
        "python312.zip\n.\nLib\\site-packages\n..\\..\nimport site\n",
        encoding="utf-8",
    )

    src_site = root / ".venv" / "Lib" / "site-packages"
    if not src_site.is_dir():
        raise FileNotFoundError(f"Missing virtualenv site-packages at {src_site}")

    dst_site = py_dir / "Lib" / "site-packages"
    dst_site.mkdir(parents=True, exist_ok=True)

    print("Copying site-packages into standalone Python runtime...")
    for entry in src_site.iterdir():
        name_lower = entry.name.lower()
        if any(
            name_lower == skip or name_lower.startswith(f"{skip}-")
            for skip in SKIP_TOP_LEVEL
        ):
            continue
        target = dst_site / entry.name
        if entry.is_dir():
            shutil.copytree(entry, target, ignore=_ignore_patterns, dirs_exist_ok=True)
        else:
            shutil.copy2(entry, target)

    # Remove C++ headers and unit tests inside torch to save space.
    for sub in ("include", "test"):
        torch_sub = dst_site / "torch" / sub
        if torch_sub.exists():
            shutil.rmtree(torch_sub)

    return py_dir / "python.exe"


def _stage_ffmpeg(runtime_dir: Path) -> Path:
    ff_bin = runtime_dir / "ffmpeg" / "bin"
    if ff_bin.exists():
        shutil.rmtree(ff_bin)
    ff_bin.mkdir(parents=True, exist_ok=True)

    for exe_name in ("ffmpeg", "ffprobe"):
        found = shutil.which(exe_name)
        if not found:
            raise FileNotFoundError(f"{exe_name} not found on PATH")
        shutil.copy2(found, ff_bin / f"{exe_name}.exe")

    return ff_bin / "ffmpeg.exe"


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    runtime_dir = root / "app" / "src-tauri" / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)

    py_exe = _stage_python(root, runtime_dir)
    ff_exe = _stage_ffmpeg(runtime_dir)

    print("Verifying staged standalone Python imports...")
    subprocess.run(
        [
            str(py_exe),
            "-c",
            (
                "import faster_whisper, ctranslate2, deep_translator, sentencepiece, "
                "edge_tts, gtts, httpx, torch, transformers, sherpa_onnx, audioread, audio_separator; "
                "print('Staged Python imports OK')"
            ),
        ],
        check=True,
    )
    subprocess.run([str(ff_exe), "-version"], check=True, stdout=subprocess.DEVNULL)
    print(f"Standalone runtime staged cleanly under {runtime_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
