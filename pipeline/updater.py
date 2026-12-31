"""Check, download, and apply GitHub Releases updates for Khmer Dub Studio."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import stat
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

DEFAULT_GITHUB_REPO = "horrorbringer/khmmer-dubbing-gpui"
_VERSION_RE = re.compile(r"(\d+)\.(\d+)\.(\d+)")
_USER_AGENT = "khmer-dub-studio-updater"


def parse_semver(version_text: str) -> tuple[int, int, int]:
    """Parse a semantic version string such as 'v0.2.4' into a sortable tuple."""
    match = _VERSION_RE.search(version_text or "")
    if not match:
        return (0, 0, 0)
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)))


def detect_platform_tag() -> str:
    """Return release asset platform identifier matching .github/workflows/release.yml."""
    machine = platform.machine().lower()
    is_arm = machine in {"arm64", "aarch64"}
    arch = "arm64" if is_arm else "x86_64"

    if sys.platform == "darwin":
        return f"macos-{arch}"
    if sys.platform.startswith("win"):
        return f"windows-{arch}"
    return f"linux-{arch}"


def _select_platform_asset(
    assets: list[dict[str, Any]],
    platform_tag: str | None = None,
) -> dict[str, Any] | None:
    tag = (platform_tag or detect_platform_tag()).strip().lower()
    valid = [a for a in assets if a.get("browser_download_url") and a.get("name")]

    preferred_ext = ".zip" if tag.startswith("windows-") else ".tar.gz"
    for asset in valid:
        name = str(asset["name"]).lower()
        if f"-{tag}{preferred_ext}" in name:
            return asset

    for asset in valid:
        name = str(asset["name"]).lower()
        if tag in name and name.endswith((".tar.gz", ".zip")):
            return asset

    # Legacy fallback for Windows .exe installers
    exe_assets = [a for a in valid if str(a["name"]).lower().endswith(".exe")]
    for asset in exe_assets:
        name = str(asset["name"]).lower()
        if "setup" in name or "x64" in name:
            return asset
    return exe_assets[0] if exe_assets else None


def _http_get_json(url: str, timeout: float = 15.0) -> tuple[int, dict[str, Any] | None]:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": _USER_AGENT,
    }
    try:
        import httpx

        resp = httpx.get(url, headers=headers, timeout=timeout, follow_redirects=True)
        if resp.status_code == 404:
            return 404, None
        if resp.status_code >= 400:
            return resp.status_code, None
        return resp.status_code, resp.json()
    except ImportError:
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", 200)
                return status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, None


def check_latest_release(
    repo: str = DEFAULT_GITHUB_REPO,
    current_version: str = "0.2.4",
    platform_tag: str | None = None,
) -> dict[str, Any]:
    """Query GitHub Releases latest endpoint and compare against current_version."""
    url = f"https://api.github.com/repos/{repo}/releases/latest"
    status, data = _http_get_json(url, timeout=15.0)
    if status == 404 or data is None:
        if status >= 400 and status != 404:
            raise RuntimeError(f"GitHub API returned HTTP {status}")
        return {
            "update_available": False,
            "current_version": current_version,
            "latest_version": current_version,
            "tag_name": "",
            "release_url": f"https://github.com/{repo}/releases",
            "download_url": "",
            "asset_name": "",
            "asset_size": 0,
            "notes": "No GitHub releases published yet.",
        }

    tag_name = str(data.get("tag_name") or "").strip()
    latest_ver = tag_name.lstrip("vV") or current_version
    asset = _select_platform_asset(data.get("assets") or [], platform_tag=platform_tag)
    update_available = parse_semver(latest_ver) > parse_semver(current_version)

    return {
        "update_available": update_available,
        "current_version": current_version,
        "latest_version": latest_ver,
        "tag_name": tag_name,
        "release_url": str(data.get("html_url") or f"https://github.com/{repo}/releases"),
        "download_url": str(asset.get("browser_download_url") or "") if asset else "",
        "asset_name": str(asset.get("name") or "") if asset else "",
        "asset_size": int(asset.get("size") or 0) if asset else 0,
        "notes": str(data.get("body") or "").strip()[:1200],
    }


def _emit_progress(
    progress_cb: Callable[[dict[str, Any]], None] | None,
    *,
    stage: str,
    percent: float,
    message: str,
    downloaded: int = 0,
    total: int = 0,
    speed_bps: int = 0,
) -> None:
    if progress_cb is None:
        return
    try:
        progress_cb(
            {
                "stage": stage,
                "downloaded": int(max(0, downloaded)),
                "total": int(max(0, total)),
                "percent": round(max(0.0, min(100.0, float(percent))), 1),
                "speed_bps": int(max(0, speed_bps)),
                "message": message,
            }
        )
    except Exception:
        pass


def download_update_archive(
    url: str,
    filename: str | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> Path:
    """Stream a release archive or installer into temp storage and return local path."""
    if not url.startswith("https://"):
        raise ValueError("Update download URL must use HTTPS.")

    raw_name = filename or url.split("?")[0].rsplit("/", 1)[-1] or "khmer-dub-studio-update.tar.gz"
    safe_name = Path(raw_name).name
    out_path = Path(tempfile.gettempdir()) / f"khmer_dub_studio_update_{safe_name}"
    tmp_part = out_path.with_name(f"{out_path.name}.part")
    headers = {"User-Agent": _USER_AGENT}
    started = time.monotonic()
    last_emit = 0.0
    downloaded = 0
    total = 0

    def _report_chunk(force: bool = False) -> None:
        nonlocal last_emit
        if progress_cb is None:
            return
        now = time.monotonic()
        if not force and (now - last_emit) < 0.12:
            return
        last_emit = now
        elapsed = max(0.05, now - started)
        speed = int(downloaded / elapsed)
        pct = (downloaded / total * 100.0) if total > 0 else 0.0
        _emit_progress(
            progress_cb,
            stage="download",
            percent=pct,
            message=f"Downloading {safe_name}…",
            downloaded=downloaded,
            total=total,
            speed_bps=speed,
        )

    _emit_progress(
        progress_cb,
        stage="download",
        percent=0.0,
        message=f"Connecting to download {safe_name}…",
    )

    try:
        import httpx

        with httpx.stream("GET", url, headers=headers, timeout=180.0, follow_redirects=True) as resp:
            if resp.status_code >= 400:
                raise RuntimeError(f"Failed to download update (HTTP {resp.status_code})")
            raw_len = (getattr(resp, "headers", None) or {}).get("content-length")
            if raw_len:
                try:
                    total = max(0, int(raw_len))
                except ValueError:
                    total = 0
            with tmp_part.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=65536):
                    if chunk:
                        fh.write(chunk)
                        downloaded += len(chunk)
                        _report_chunk(force=False)
    except ImportError:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=180.0) as resp:
            raw_len = resp.headers.get("Content-Length") if getattr(resp, "headers", None) else None
            if raw_len:
                try:
                    total = max(0, int(raw_len))
                except ValueError:
                    total = 0
            with tmp_part.open("wb") as fh:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    fh.write(chunk)
                    downloaded += len(chunk)
                    _report_chunk(force=False)

    if total == 0:
        total = downloaded
    _report_chunk(force=True)
    tmp_part.replace(out_path)
    return out_path


def download_update_installer(
    url: str,
    filename: str | None = None,
) -> Path:
    """Backwards-compatible alias for downloading a release asset."""
    return download_update_archive(url=url, filename=filename)


def _safe_extract_archive(archive_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    name_lower = archive_path.name.lower()

    if name_lower.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            for member in zf.infolist():
                target = (dest_dir / member.filename).resolve()
                if not str(target).startswith(str(dest_resolved)):
                    raise RuntimeError(f"Unsafe archive path: {member.filename}")
            zf.extractall(dest_dir)
    elif name_lower.endswith((".tar.gz", ".tgz")):
        with tarfile.open(archive_path, "r:gz") as tf:
            for member in tf.getmembers():
                target = (dest_dir / member.name).resolve()
                if not str(target).startswith(str(dest_resolved)):
                    raise RuntimeError(f"Unsafe archive path: {member.name}")
            if sys.version_info >= (3, 12):
                tf.extractall(dest_dir, filter="data")
            else:
                tf.extractall(dest_dir)
    else:
        raise RuntimeError(f"Unsupported release archive format: {archive_path.name}")


def _find_extracted_release_root(stage_dir: Path) -> Path:
    if (stage_dir / "pipeline" / "run_all.py").is_file():
        return stage_dir
    for child in stage_dir.iterdir():
        if child.is_dir() and (child / "pipeline" / "run_all.py").is_file():
            return child
    raise RuntimeError("Downloaded archive does not contain pipeline/run_all.py")


def _files_identical(src: Path, dst: Path) -> bool:
    if not dst.is_file():
        return False
    try:
        if src.stat().st_size != dst.stat().st_size:
            return False
        h_src = hashlib.sha256()
        h_dst = hashlib.sha256()
        with src.open("rb") as f_src, dst.open("rb") as f_dst:
            while True:
                c_src = f_src.read(65536)
                c_dst = f_dst.read(65536)
                if not c_src and not c_dst:
                    return h_src.digest() == h_dst.digest()
                h_src.update(c_src)
                h_dst.update(c_dst)
    except OSError:
        return False


def _replace_file_safe(src_file: Path, dst_file: Path, *, executable: bool = False) -> bool:
    """Safely replace an executable or DLL in place (handles Windows locked files)."""
    if _files_identical(src_file, dst_file):
        return False

    dst_file.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform.startswith("win"):
        if dst_file.exists():
            backup = dst_file.with_name(f"{dst_file.name}.old")
            if backup.exists():
                try:
                    backup.unlink()
                except OSError:
                    backup = dst_file.with_name(f"{dst_file.name}.{os.getpid()}.old")
            os.replace(dst_file, backup)
        shutil.copy2(src_file, dst_file)
    else:
        tmp_file = dst_file.with_name(f".{dst_file.name}.new")
        shutil.copy2(src_file, tmp_file)
        if executable:
            mode = tmp_file.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
            os.chmod(tmp_file, mode)
        os.replace(tmp_file, dst_file)
    return True


def _replace_executable(src_bin: Path, dst_bin: Path) -> None:
    _replace_file_safe(src_bin, dst_bin, executable=True)


def _sync_bundled_tree(src_dir: Path, dst_dir: Path, *, executable: bool = False) -> int:
    updated_count = 0
    for src_path in src_dir.rglob("*"):
        if not src_path.is_file():
            continue
        rel = src_path.relative_to(src_dir)
        dst_path = dst_dir / rel
        if _replace_file_safe(src_path, dst_path, executable=executable):
            updated_count += 1
    return updated_count


def apply_release_update(
    url: str,
    install_dir: str | Path,
    filename: str | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Download and apply a release archive in-place without touching persistent runtime."""
    target_root = Path(install_dir).resolve()
    if not (target_root / "pipeline").is_dir():
        raise RuntimeError(f"Invalid install directory: {target_root}")

    if progress_cb is not None:
        # Map download 0..100% into overall 0..72% so extract/install advance smoothly.
        def _dl_cb(ev: dict[str, Any]) -> None:
            raw_pct = float(ev.get("percent", 0.0))
            _emit_progress(
                progress_cb,
                stage="download",
                percent=raw_pct * 0.72,
                message=str(ev.get("message") or "Downloading update…"),
                downloaded=int(ev.get("downloaded", 0)),
                total=int(ev.get("total", 0)),
                speed_bps=int(ev.get("speed_bps", 0)),
            )

        archive_path = download_update_archive(url=url, filename=filename, progress_cb=_dl_cb)
    else:
        archive_path = download_update_archive(url=url, filename=filename)
    stage_dir = Path(tempfile.mkdtemp(prefix="khmer_dub_stage_"))
    updated_items: list[str] = []

    try:
        _emit_progress(
            progress_cb,
            stage="extract",
            percent=78.0,
            message="Extracting release archive…",
        )
        _safe_extract_archive(archive_path, stage_dir)
        release_root = _find_extracted_release_root(stage_dir)

        bin_name = "khmer-dub-studio.exe" if sys.platform.startswith("win") else "khmer-dub-studio"
        src_bin = release_root / bin_name
        if not src_bin.is_file():
            raise RuntimeError(f"Downloaded archive is missing {bin_name}")

        _emit_progress(
            progress_cb,
            stage="install",
            percent=88.0,
            message="Installing updated app & dubbing pipeline…",
        )

        # 1. Replace pipeline/ cleanly via swap
        new_pipeline = target_root / ".pipeline.new"
        old_pipeline = target_root / ".pipeline.old"
        if new_pipeline.exists():
            shutil.rmtree(new_pipeline, ignore_errors=True)
        if old_pipeline.exists():
            shutil.rmtree(old_pipeline, ignore_errors=True)
        shutil.copytree(release_root / "pipeline", new_pipeline)
        os.replace(target_root / "pipeline", old_pipeline)
        try:
            os.replace(new_pipeline, target_root / "pipeline")
        except Exception:
            os.replace(old_pipeline, target_root / "pipeline")
            raise
        shutil.rmtree(old_pipeline, ignore_errors=True)
        updated_items.append("pipeline/")

        # 2. Replace top-level metadata files
        for fname in ("requirements.txt", "README.md"):
            src_f = release_root / fname
            if src_f.is_file():
                shutil.copy2(src_f, target_root / fname)
                updated_items.append(fname)

        # 3. Replace bundled uv tool if shipped (leaving user runtime untouched)
        src_uv_dir = release_root / "runtime" / "uv"
        if src_uv_dir.is_dir():
            dst_uv_dir = target_root / "runtime" / "uv"
            dst_uv_dir.mkdir(parents=True, exist_ok=True)
            for item in src_uv_dir.iterdir():
                if item.is_file():
                    dst_item = dst_uv_dir / item.name
                    _replace_executable(item, dst_item)
            updated_items.append("runtime/uv/")

        # 3b. Replace bundled runtime shared libraries & GStreamer plugins (Windows self-contained zip)
        bundled_libs_updated = 0
        for item in release_root.iterdir():
            if item.is_file() and item.name.lower().endswith((".dll", ".dylib")):
                if _replace_file_safe(item, target_root / item.name):
                    bundled_libs_updated += 1
        if bundled_libs_updated:
            updated_items.append(f"shared-libs ({bundled_libs_updated})")

        for rel_dir, is_exec in (
            ("lib/gstreamer-1.0", False),
            ("lib/gio", False),
            ("libexec/gstreamer-1.0", True),
        ):
            src_sub = release_root / rel_dir
            if src_sub.is_dir():
                _sync_bundled_tree(src_sub, target_root / rel_dir, executable=is_exec)
                updated_items.append(f"{rel_dir}/")

        # 4. Replace main application binary last
        dst_bin = target_root / bin_name
        _replace_executable(src_bin, dst_bin)
        updated_items.append(bin_name)

        _emit_progress(
            progress_cb,
            stage="done",
            percent=100.0,
            message="Update installed — ready to restart",
        )
        return {
            "ok": True,
            "install_dir": str(target_root),
            "executable": str(dst_bin),
            "updated": updated_items,
        }
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)
        archive_path.unlink(missing_ok=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pipeline.updater",
        description="Check, download, or apply updates from GitHub Releases.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    check_p = sub.add_parser("check", help="Check latest GitHub release.")
    check_p.add_argument("--repo", default=DEFAULT_GITHUB_REPO)
    check_p.add_argument("--current-version", default="0.2.4")
    check_p.add_argument("--platform", default=None)
    check_p.add_argument("--json", action="store_true")

    dl_p = sub.add_parser("download", help="Download release asset.")
    dl_p.add_argument("--url", required=True)
    dl_p.add_argument("--filename", default=None)
    dl_p.add_argument("--json", action="store_true")

    apply_p = sub.add_parser("apply", help="Download and apply release archive in place.")
    apply_p.add_argument("--url", required=True)
    apply_p.add_argument("--install-dir", required=True)
    apply_p.add_argument("--filename", default=None)
    apply_p.add_argument("--json", action="store_true")
    apply_p.add_argument("--progress-json", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "check":
        info = check_latest_release(
            repo=args.repo,
            current_version=args.current_version,
            platform_tag=args.platform,
        )
        if args.json:
            print(json.dumps(info, ensure_ascii=False))
        else:
            print(
                f"Current={info['current_version']} Latest={info['latest_version']} "
                f"UpdateAvailable={info['update_available']}"
            )
        return 0

    if args.command == "apply":
        progress_cb = None
        if getattr(args, "progress_json", False):
            def _stderr_progress(ev: dict[str, Any]) -> None:
                print(
                    f"PROGRESS_JSON:{json.dumps(ev, ensure_ascii=False)}",
                    file=sys.stderr,
                    flush=True,
                )

            progress_cb = _stderr_progress
        result = apply_release_update(
            url=args.url,
            install_dir=args.install_dir,
            filename=args.filename,
            progress_cb=progress_cb,
        )
        if args.json:
            print(json.dumps(result, ensure_ascii=False))
        else:
            print(f"Applied update in {result['install_dir']}")
        return 0

    path = download_update_archive(url=args.url, filename=args.filename)
    if args.json:
        print(json.dumps({"installer_path": str(path)}, ensure_ascii=False))
    else:
        print(f"Downloaded update to {path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # pragma: no cover
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
