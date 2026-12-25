"""Compute device detection and CUDA/CPU fallback helpers."""

from __future__ import annotations

import os
import shutil
import subprocess
from typing import Any


def _has_windows_ct2_cuda_runtime() -> bool:
    """Return True if CUDA 12 cuBLAS DLL required by CTranslate2 is loadable on Windows."""
    if os.name != "nt":
        return True
    import ctypes
    from pathlib import Path

    try:
        ctypes.WinDLL("cublas64_12.dll")
        return True
    except OSError:
        pass

    # If PyTorch CUDA or nvidia-cublas-cu12 wheels are installed, register their DLL dirs.
    try:
        import ctranslate2

        site_packages = Path(ctranslate2.__file__).resolve().parent.parent
        candidate_dirs = [
            site_packages / "torch" / "lib",
            site_packages / "nvidia" / "cublas" / "bin",
        ]
        for dll_dir in candidate_dirs:
            if (dll_dir / "cublas64_12.dll").is_file():
                try:
                    os.add_dll_directory(str(dll_dir))
                except OSError:
                    pass
                try:
                    ctypes.WinDLL(str(dll_dir / "cublas64_12.dll"))
                    return True
                except OSError:
                    pass
    except Exception:
        pass
    return False


def _has_linux_ct2_cuda_runtime() -> bool:
    """Return True if CUDA 12 cuBLAS shared library required by CTranslate2 is loadable on Linux."""
    if os.name == "nt":
        return True
    import ctypes
    from pathlib import Path

    try:
        ctypes.CDLL("libcublas.so.12")
        return True
    except OSError:
        pass

    try:
        import ctranslate2

        site_packages = Path(ctranslate2.__file__).resolve().parent.parent
        candidate_libs = [
            site_packages / "nvidia" / "cublas" / "lib" / "libcublas.so.12",
            site_packages / "torch" / "lib" / "libcublas.so.12",
        ]
        for lib_path in candidate_libs:
            if lib_path.is_file():
                try:
                    ctypes.CDLL(str(lib_path))
                    return True
                except OSError:
                    pass
    except Exception:
        pass
    return False


def _has_usable_ct2_cuda_gpu() -> bool:
    """Reject old/low-VRAM GPUs (e.g. Maxwell sm_50 2GB) that only support float32 and OOM."""
    supported = get_ctranslate2_supported_compute_types("cuda")
    if not supported or not (supported <= {"float32"}):
        return True
    smi = shutil.which("nvidia-smi")
    if not smi:
        return True
    try:
        proc = subprocess.run(
            [smi, "--query-gpu=compute_cap,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode != 0:
            return True
        parsed_any = False
        usable_any = False
        for line in proc.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 2:
                continue
            try:
                cap = float(parts[0])
                mem_mb = float(parts[1])
            except ValueError:
                continue
            parsed_any = True
            if cap >= 5.3 and mem_mb >= 3072:
                usable_any = True
                break
        if parsed_any and not usable_any:
            return False
    except Exception:
        pass
    return True


def get_ctranslate2_cuda_count() -> int:
    """Return number of usable CUDA devices visible to CTranslate2 (0 if unavailable)."""
    try:
        import ctranslate2

        count = int(ctranslate2.get_cuda_device_count())
        if count <= 0:
            return 0
        if not _has_windows_ct2_cuda_runtime() or not _has_linux_ct2_cuda_runtime():
            return 0
        if not _has_usable_ct2_cuda_gpu():
            return 0
        return count
    except Exception:
        return 0


def is_torch_cuda_available() -> bool:
    """Return True if PyTorch sees at least one working CUDA GPU."""
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        # Verify a kernel can actually execute on this GPU (catches unsupported
        # older architectures like Maxwell sm_50 on modern PyTorch CUDA builds).
        x = torch.zeros(1, device="cuda")
        _ = (x + 1).item()
        return True
    except Exception:
        return False


def get_ctranslate2_supported_compute_types(target_device: str) -> set[str]:
    """Return supported CTranslate2 compute types for the given device."""
    try:
        import ctranslate2

        return set(ctranslate2.get_supported_compute_types(target_device))
    except Exception:
        return set()


def _pick_auto_compute_type(target_device: str) -> str:
    """Choose the fastest supported CTranslate2 compute type for a device."""
    supported = get_ctranslate2_supported_compute_types(target_device)
    if target_device == "cuda":
        if not supported:
            return "float16"
        for candidate in ("float16", "int8_float16", "int8", "float32"):
            if candidate in supported:
                return candidate
        return sorted(supported)[0]

    if not supported or "int8" in supported:
        return "int8"
    for candidate in ("int8_float32", "float32"):
        if candidate in supported:
            return candidate
    return sorted(supported)[0]


def resolve_ctranslate2_device(
    preferred_device: str = "auto",
    preferred_compute_type: str = "auto",
) -> tuple[str, str]:
    """Resolve (device, compute_type) for faster-whisper and CTranslate2 NLLB."""
    env_override = os.environ.get("KHMER_DUBBING_DEVICE", "").strip().lower()
    choice = (env_override or preferred_device or "auto").strip().lower()

    if choice == "cpu":
        ct = (
            _pick_auto_compute_type("cpu")
            if preferred_compute_type == "auto"
            else preferred_compute_type
        )
        return "cpu", ct

    if choice == "cuda":
        ct = (
            _pick_auto_compute_type("cuda")
            if preferred_compute_type == "auto"
            else preferred_compute_type
        )
        return "cuda", ct

    if get_ctranslate2_cuda_count() > 0:
        ct = (
            _pick_auto_compute_type("cuda")
            if preferred_compute_type == "auto"
            else preferred_compute_type
        )
        return "cuda", ct

    ct = (
        _pick_auto_compute_type("cpu")
        if preferred_compute_type == "auto"
        else preferred_compute_type
    )
    return "cpu", ct


def resolve_torch_device(preferred_device: str = "auto") -> str:
    """Resolve 'cuda' or 'cpu' for PyTorch inference (e.g., vocal separation)."""
    env_override = os.environ.get("KHMER_DUBBING_DEVICE", "").strip().lower()
    choice = (env_override or preferred_device or "auto").strip().lower()

    if choice == "cpu":
        return "cpu"
    if choice == "cuda":
        return "cuda" if is_torch_cuda_available() else "cpu"
    return "cuda" if is_torch_cuda_available() else "cpu"


def detect_nvidia_gpu_name() -> str:
    """Query the first NVIDIA GPU name via nvidia-smi, or empty string."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return ""
    try:
        proc = subprocess.run(
            [smi, "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0:
            return ""
        for line in proc.stdout.splitlines():
            name = line.strip()
            if name:
                return name
        return ""
    except Exception:
        return ""


def probe_gpu_capabilities() -> dict[str, Any]:
    """Return a structured summary of local GPU & CUDA readiness."""
    gpu_name = detect_nvidia_gpu_name()
    ct2_gpus = get_ctranslate2_cuda_count()
    torch_cuda = is_torch_cuda_available()
    device, compute_type = resolve_ctranslate2_device()
    return {
        "gpu_name": gpu_name,
        "ctranslate2_cuda_count": ct2_gpus,
        "torch_cuda_available": torch_cuda,
        "cuda_ready": ct2_gpus > 0 or torch_cuda,
        "device": device,
        "compute_type": compute_type,
    }
