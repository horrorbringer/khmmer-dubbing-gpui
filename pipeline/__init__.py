"""Khmer Video Dubbing local CLI pipeline modules."""

from __future__ import annotations

import os
import sys
from pathlib import Path

_WIN_DLL_DIR_HANDLE = None

if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
    _app_dir = Path(__file__).resolve().parent.parent
    if (_app_dir / "vcruntime140.dll").is_file() or (_app_dir / "msvcp140.dll").is_file():
        try:
            _WIN_DLL_DIR_HANDLE = os.add_dll_directory(str(_app_dir))
        except OSError:
            _WIN_DLL_DIR_HANDLE = None
