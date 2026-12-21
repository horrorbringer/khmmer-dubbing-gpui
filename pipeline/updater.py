"""Check and download GitHub Releases updates for Khmer Dub Studio."""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

DEFAULT_GITHUB_REPO = "horrorbringer/khmer-dubbing"
_VERSION_RE = re.compile(r"(\d+)\.(\d+)\.(\d+)")


def parse_semver(version_text: str) -> tuple[int, int, int]:
    """Parse a semantic version string such as 'v0.1.2' into a sortable tuple."""
    match = _VERSION_RE.search(version_text or "")
    if not match:
        return (0, 0, 0)
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)))


def _select_windows_installer_asset(assets: list[dict[str, Any]]) -> dict[str, Any] | None:
    exe_assets = [
        asset
        for asset in assets
        if str(asset.get("name", "")).lower().endswith(".exe")
        and asset.get("browser_download_url")
    ]
    for asset in exe_assets:
        name_lower = str(asset.get("name", "")).lower()
        if "setup" in name_lower or "x64" in name_lower:
            return asset
    return exe_assets[0] if exe_assets else None


def check_latest_release(
    repo: str = DEFAULT_GITHUB_REPO,
    current_version: str = "0.1.2",
) -> dict[str, Any]:
    """Query GitHub Releases latest endpoint and compare against current_version."""
    import httpx

    url = f"https://api.github.com/repos/{repo}/releases/latest"
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "khmer-dubbing-updater",
    }
    resp = httpx.get(url, headers=headers, timeout=15.0, follow_redirects=True)
    if resp.status_code == 404:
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
    if resp.status_code >= 400:
        raise RuntimeError(f"GitHub API returned HTTP {resp.status_code}")

    data = resp.json()
    tag_name = str(data.get("tag_name") or "").strip()
    latest_ver = tag_name.lstrip("vV") or current_version
    asset = _select_windows_installer_asset(data.get("assets") or [])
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


def download_update_installer(
    url: str,
    filename: str | None = None,
) -> Path:
    """Stream the release installer .exe into temp storage and return local path."""
    import httpx

    if not url.startswith("https://"):
        raise ValueError("Update download URL must use HTTPS.")

    safe_name = Path(filename or url.split("?")[0].rsplit("/", 1)[-1] or "Khmer-Dubbing-setup.exe").name
    if not safe_name.lower().endswith(".exe"):
        safe_name += ".exe"

    out_path = Path(tempfile.gettempdir()) / f"khmer_dubbing_update_{safe_name}"
    tmp_part = out_path.with_suffix(".exe.part")
    headers = {"User-Agent": "khmer-dubbing-updater"}

    with httpx.stream("GET", url, headers=headers, timeout=120.0, follow_redirects=True) as resp:
        if resp.status_code >= 400:
            raise RuntimeError(f"Failed to download update (HTTP {resp.status_code})")
        with tmp_part.open("wb") as fh:
            for chunk in resp.iter_bytes(chunk_size=65536):
                if chunk:
                    fh.write(chunk)

    tmp_part.replace(out_path)
    return out_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pipeline.updater",
        description="Check or download updates from GitHub Releases.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    check_p = sub.add_parser("check", help="Check latest GitHub release.")
    check_p.add_argument("--repo", default=DEFAULT_GITHUB_REPO)
    check_p.add_argument("--current-version", default="0.1.2")
    check_p.add_argument("--json", action="store_true")

    dl_p = sub.add_parser("download", help="Download installer .exe.")
    dl_p.add_argument("--url", required=True)
    dl_p.add_argument("--filename", default=None)
    dl_p.add_argument("--json", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "check":
        info = check_latest_release(repo=args.repo, current_version=args.current_version)
        if args.json:
            print(json.dumps(info, ensure_ascii=False))
        else:
            print(
                f"Current={info['current_version']} Latest={info['latest_version']} "
                f"UpdateAvailable={info['update_available']}"
            )
        return 0

    path = download_update_installer(url=args.url, filename=args.filename)
    if args.json:
        print(json.dumps({"installer_path": str(path)}, ensure_ascii=False))
    else:
        print(f"Downloaded installer to {path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # pragma: no cover
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
