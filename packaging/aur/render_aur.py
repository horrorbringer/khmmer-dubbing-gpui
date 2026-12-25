#!/usr/bin/env python3
"""Render AUR PKGBUILD and matching .SRCINFO for khmer-dub-studio-bin."""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

DEFAULT_REPO = "horrorbringer/khmmer-dubbing-gpui"
PKGNAME = "khmer-dub-studio-bin"
PKGDESC = "Lightweight native GPUI desktop studio for local Khmer video dubbing"
LICENSE = "MIT"

DEPENDS = [
    "gstreamer",
    "gst-plugins-base",
    "gst-plugins-good",
    "gst-plugins-bad",
    "gst-libav",
    "vulkan-icd-loader",
    "hicolor-icon-theme",
]

OPTDEPENDS = [
    "ffmpeg: system FFmpeg (optional; app auto-provisions static FFmpeg if absent)",
    "cuda: NVIDIA GPU acceleration for local Whisper and vocal separation",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def render_pkgbuild(
    *,
    version: str,
    pkgrel: int,
    repo: str,
    sha256_x86_64: str,
    sha256_aarch64: str,
    sha256_desktop: str,
    sha256_svg: str,
) -> str:
    url = f"https://github.com/{repo}"
    depends_block = "\n".join(f"  '{dep}'" for dep in DEPENDS)
    optdepends_block = "\n".join(f"  '{opt}'" for opt in OPTDEPENDS)

    return f"""# Maintainer: Khmer Dub Studio Contributors <noreply@github.com>
pkgname={PKGNAME}
pkgver={version}
pkgrel={pkgrel}
pkgdesc="{PKGDESC}"
arch=('x86_64' 'aarch64')
url="{url}"
license=('{LICENSE}')
provides=('khmer-dub-studio')
conflicts=('khmer-dub-studio')
depends=(
{depends_block}
)
optdepends=(
{optdepends_block}
)
options=('!strip')

source=(
  'khmer-dub-studio.desktop'
  'khmer-dub-studio.svg'
)
source_x86_64=(
  "khmer-dub-studio-v${{pkgver}}-linux-x86_64.tar.gz::${{url}}/releases/download/v${{pkgver}}/khmer-dub-studio-v${{pkgver}}-linux-x86_64.tar.gz"
)
source_aarch64=(
  "khmer-dub-studio-v${{pkgver}}-linux-arm64.tar.gz::${{url}}/releases/download/v${{pkgver}}/khmer-dub-studio-v${{pkgver}}-linux-arm64.tar.gz"
)

sha256sums=(
  '{sha256_desktop}'
  '{sha256_svg}'
)
sha256sums_x86_64=(
  '{sha256_x86_64}'
)
sha256sums_aarch64=(
  '{sha256_aarch64}'
)

package() {{
  local _arch="x86_64"
  if [[ "$CARCH" == "aarch64" ]]; then
    _arch="arm64"
  fi
  local _src="${{srcdir}}/khmer-dub-studio-v${{pkgver}}-linux-${{_arch}}"

  install -dm755 "${{pkgdir}}/opt/khmer-dub-studio" "${{pkgdir}}/usr/bin"
  cp -a "${{_src}}/." "${{pkgdir}}/opt/khmer-dub-studio/"
  chmod 755 "${{pkgdir}}/opt/khmer-dub-studio/khmer-dub-studio"
  if [[ -f "${{pkgdir}}/opt/khmer-dub-studio/runtime/uv/uv" ]]; then
    chmod 755 "${{pkgdir}}/opt/khmer-dub-studio/runtime/uv/uv"
  fi

  ln -sf /opt/khmer-dub-studio/khmer-dub-studio "${{pkgdir}}/usr/bin/khmer-dub-studio"
  install -Dm644 "${{srcdir}}/khmer-dub-studio.desktop" \\
    "${{pkgdir}}/usr/share/applications/khmer-dub-studio.desktop"
  install -Dm644 "${{srcdir}}/khmer-dub-studio.svg" \\
    "${{pkgdir}}/usr/share/icons/hicolor/scalable/apps/khmer-dub-studio.svg"
}}
"""


def render_srcinfo(
    *,
    version: str,
    pkgrel: int,
    repo: str,
    sha256_x86_64: str,
    sha256_aarch64: str,
    sha256_desktop: str,
    sha256_svg: str,
) -> str:
    url = f"https://github.com/{repo}"
    lines = [
        f"pkgbase = {PKGNAME}",
        f"\tpkgdesc = {PKGDESC}",
        f"\tpkgver = {version}",
        f"\tpkgrel = {pkgrel}",
        f"\turl = {url}",
        "\tarch = x86_64",
        "\tarch = aarch64",
        f"\tlicense = {LICENSE}",
    ]
    for dep in DEPENDS:
        lines.append(f"\tdepends = {dep}")
    for opt in OPTDEPENDS:
        lines.append(f"\toptdepends = {opt}")
    lines.extend(
        [
            "\tprovides = khmer-dub-studio",
            "\tconflicts = khmer-dub-studio",
            "\toptions = !strip",
            "\tsource = khmer-dub-studio.desktop",
            "\tsource = khmer-dub-studio.svg",
            f"\tsha256sums = {sha256_desktop}",
            f"\tsha256sums = {sha256_svg}",
            f"\tsource_x86_64 = khmer-dub-studio-v{version}-linux-x86_64.tar.gz::{url}/releases/download/v{version}/khmer-dub-studio-v{version}-linux-x86_64.tar.gz",
            f"\tsha256sums_x86_64 = {sha256_x86_64}",
            f"\tsource_aarch64 = khmer-dub-studio-v{version}-linux-arm64.tar.gz::{url}/releases/download/v{version}/khmer-dub-studio-v{version}-linux-arm64.tar.gz",
            f"\tsha256sums_aarch64 = {sha256_aarch64}",
            "",
            f"pkgname = {PKGNAME}",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render AUR PKGBUILD and .SRCINFO")
    parser.add_argument("--version", required=True, help="Release version without leading v (e.g. 0.3.2)")
    parser.add_argument("--pkgrel", type=int, default=1)
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--sha256-x86_64", required=True)
    parser.add_argument("--sha256-aarch64", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    version = args.version.lstrip("vV").strip()
    if "-" in version:
        raise SystemExit(f"AUR pkgver cannot contain hyphens: {version!r}")

    here = Path(__file__).resolve().parent
    desktop_src = here / "khmer-dub-studio.desktop"
    svg_src = here / "khmer-dub-studio.svg"
    if not svg_src.is_file():
        svg_src = here.parent.parent / "assets" / "icons" / "logo.svg"

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    desktop_dst = out_dir / "khmer-dub-studio.desktop"
    svg_dst = out_dir / "khmer-dub-studio.svg"
    if desktop_src.resolve() != desktop_dst.resolve():
        shutil.copy2(desktop_src, desktop_dst)
    if svg_src.resolve() != svg_dst.resolve():
        shutil.copy2(svg_src, svg_dst)

    sha_desktop = sha256_file(desktop_dst)
    sha_svg = sha256_file(svg_dst)

    pkgbuild = render_pkgbuild(
        version=version,
        pkgrel=args.pkgrel,
        repo=args.repo,
        sha256_x86_64=args.sha256_x86_64,
        sha256_aarch64=args.sha256_aarch64,
        sha256_desktop=sha_desktop,
        sha256_svg=sha_svg,
    )
    srcinfo = render_srcinfo(
        version=version,
        pkgrel=args.pkgrel,
        repo=args.repo,
        sha256_x86_64=args.sha256_x86_64,
        sha256_aarch64=args.sha256_aarch64,
        sha256_desktop=sha_desktop,
        sha256_svg=sha_svg,
    )

    (out_dir / "PKGBUILD").write_text(pkgbuild, encoding="utf-8")
    (out_dir / ".SRCINFO").write_text(srcinfo, encoding="utf-8")
    print(f"Rendered AUR package {PKGNAME} {version}-{args.pkgrel} into {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
