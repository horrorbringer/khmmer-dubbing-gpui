"""Tests for GitHub Releases updater helper."""

from __future__ import annotations

import json
import tarfile
import zipfile
from pathlib import Path

import httpx
import pytest

from pipeline import updater


def test_parse_semver_and_check_latest_release(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert updater.parse_semver("v0.2.5") > updater.parse_semver("0.2.4")
    assert updater.parse_semver("0.1.0") == (0, 1, 0)

    class FakeResp:
        def __init__(self, status_code: int, data: dict[str, object]) -> None:
            self.status_code = status_code
            self._data = data

        def json(self) -> dict[str, object]:
            return self._data

    monkeypatch.setattr(
        httpx,
        "get",
        lambda *_args, **_kwargs: FakeResp(
            200,
            {
                "tag_name": "v0.3.0",
                "html_url": "https://github.com/horrorbringer/khmmer-dubbing-gpui/releases/tag/v0.3.0",
                "body": "Zero-setup uv runtime & in-app updates",
                "assets": [
                    {
                        "name": "khmer-dub-studio-v0.3.0-linux-x86_64.tar.gz",
                        "size": 24000000,
                        "browser_download_url": "https://github.com/horrorbringer/khmmer-dubbing-gpui/releases/download/v0.3.0/khmer-dub-studio-v0.3.0-linux-x86_64.tar.gz",
                    },
                    {
                        "name": "khmer-dub-studio-v0.3.0-windows-x86_64.zip",
                        "size": 25000000,
                        "browser_download_url": "https://github.com/horrorbringer/khmmer-dubbing-gpui/releases/download/v0.3.0/khmer-dub-studio-v0.3.0-windows-x86_64.zip",
                    },
                ],
            },
        ),
    )

    code = updater.main(
        ["check", "--current-version", "0.2.4", "--platform", "linux-x86_64", "--json"]
    )
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["update_available"] is True
    assert out["latest_version"] == "0.3.0"
    assert out["asset_name"] == "khmer-dub-studio-v0.3.0-linux-x86_64.tar.gz"


def test_download_update_installer_streams_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FakeStream:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def iter_bytes(self, chunk_size: int = 65536):
            yield b"FAKE_ARCHIVE_BYTES"

    monkeypatch.setattr(httpx, "stream", lambda *_args, **_kwargs: FakeStream())
    monkeypatch.setattr(updater.tempfile, "gettempdir", lambda: str(tmp_path))

    out_path = updater.download_update_installer(
        "https://github.com/horrorbringer/khmmer-dubbing-gpui/releases/download/v0.3.0/khmer-dub-studio-v0.3.0-linux-x86_64.tar.gz",
        filename="khmer-dub-studio-v0.3.0-linux-x86_64.tar.gz",
    )
    assert out_path.is_file()
    assert out_path.read_bytes() == b"FAKE_ARCHIVE_BYTES"


def test_apply_release_update_replaces_app_files_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Build an existing install directory
    install_dir = tmp_path / "installed"
    (install_dir / "pipeline").mkdir(parents=True)
    (install_dir / "pipeline" / "run_all.py").write_text("old", encoding="utf-8")
    (install_dir / "requirements.txt").write_text("httpx>=0.27\n", encoding="utf-8")
    bin_name = "khmer-dub-studio.exe" if updater.sys.platform.startswith("win") else "khmer-dub-studio"
    (install_dir / bin_name).write_bytes(b"OLD_BIN")

    # Build a fake release .tar.gz archive
    src_stage = tmp_path / "pkg_src" / "khmer-dub-studio-v0.3.0-linux-x86_64"
    (src_stage / "pipeline").mkdir(parents=True)
    (src_stage / "pipeline" / "run_all.py").write_text("new_pipeline", encoding="utf-8")
    (src_stage / "requirements.txt").write_text("httpx>=0.28\n", encoding="utf-8")
    (src_stage / bin_name).write_bytes(b"NEW_BIN")
    archive_file = tmp_path / "update.tar.gz"
    with tarfile.open(archive_file, "w:gz") as tf:
        tf.add(src_stage, arcname=src_stage.name)

    monkeypatch.setattr(updater, "download_update_archive", lambda **_kw: archive_file)

    result = updater.apply_release_update(
        url="https://github.com/horrorbringer/khmmer-dubbing-gpui/releases/download/v0.3.0/update.tar.gz",
        install_dir=install_dir,
    )
    assert result["ok"] is True
    assert (install_dir / "pipeline" / "run_all.py").read_text(encoding="utf-8") == "new_pipeline"
    assert (install_dir / "requirements.txt").read_text(encoding="utf-8") == "httpx>=0.28\n"
    assert (install_dir / bin_name).read_bytes() == b"NEW_BIN"


def test_apply_release_update_copies_bundled_gstreamer_dlls_and_plugins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_dir = tmp_path / "installed_win"
    (install_dir / "pipeline").mkdir(parents=True)
    (install_dir / "pipeline" / "run_all.py").write_text("old", encoding="utf-8")
    bin_name = "khmer-dub-studio.exe" if updater.sys.platform.startswith("win") else "khmer-dub-studio"
    (install_dir / bin_name).write_bytes(b"OLD_BIN")
    (install_dir / "gstbase-1.0-0.dll").write_bytes(b"OLD_DLL")

    src_stage = tmp_path / "win_stage" / "khmer-dub-studio-v0.3.2-windows-x86_64"
    (src_stage / "pipeline").mkdir(parents=True)
    (src_stage / "pipeline" / "run_all.py").write_text("new", encoding="utf-8")
    (src_stage / bin_name).write_bytes(b"NEW_BIN")
    (src_stage / "gstbase-1.0-0.dll").write_bytes(b"NEW_GST_BASE_DLL")
    (src_stage / "gstreamer-1.0-0.dll").write_bytes(b"NEW_GST_CORE_DLL")
    (src_stage / "lib" / "gstreamer-1.0").mkdir(parents=True)
    (src_stage / "lib" / "gstreamer-1.0" / "gstplayback.dll").write_bytes(b"PLAYBACK_PLUGIN")
    (src_stage / "libexec" / "gstreamer-1.0").mkdir(parents=True)
    (src_stage / "libexec" / "gstreamer-1.0" / "gst-plugin-scanner.exe").write_bytes(b"SCANNER")

    archive_file = tmp_path / "update.zip"
    with zipfile.ZipFile(archive_file, "w") as zf:
        for file_path in src_stage.rglob("*"):
            if file_path.is_file():
                zf.write(file_path, arcname=file_path.relative_to(src_stage.parent))

    monkeypatch.setattr(updater, "download_update_archive", lambda **_kw: archive_file)

    result = updater.apply_release_update(
        url="https://github.com/horrorbringer/khmmer-dubbing-gpui/releases/download/v0.3.2/update.zip",
        install_dir=install_dir,
    )
    assert result["ok"] is True
    assert (install_dir / "gstbase-1.0-0.dll").read_bytes() == b"NEW_GST_BASE_DLL"
    assert (install_dir / "gstreamer-1.0-0.dll").read_bytes() == b"NEW_GST_CORE_DLL"
    assert (install_dir / "lib" / "gstreamer-1.0" / "gstplayback.dll").read_bytes() == b"PLAYBACK_PLUGIN"
    assert (
        install_dir / "libexec" / "gstreamer-1.0" / "gst-plugin-scanner.exe"
    ).read_bytes() == b"SCANNER"


def test_select_platform_asset_prefers_windows_zip_over_setup_exe_for_in_place_updates() -> None:
    assets = [
        {
            "name": "khmer-dub-studio-v0.3.2-windows-x86_64-setup.exe",
            "browser_download_url": "https://example.com/setup.exe",
        },
        {
            "name": "khmer-dub-studio-v0.3.2-windows-x86_64.zip",
            "browser_download_url": "https://example.com/portable.zip",
        },
        {
            "name": "khmer-dub-studio-v0.3.2-windows-arm64-setup.exe",
            "browser_download_url": "https://example.com/arm64-setup.exe",
        },
        {
            "name": "khmer-dub-studio-v0.3.2-windows-arm64.zip",
            "browser_download_url": "https://example.com/arm64-portable.zip",
        },
    ]
    picked_x64 = updater._select_platform_asset(assets, platform_tag="windows-x86_64")
    picked_arm = updater._select_platform_asset(assets, platform_tag="windows-arm64")
    assert picked_x64 is not None and picked_x64["name"].endswith("windows-x86_64.zip")
    assert picked_arm is not None and picked_arm["name"].endswith("windows-arm64.zip")


def test_apply_release_update_emits_progress_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_dir = tmp_path / "installed_prog"
    (install_dir / "pipeline").mkdir(parents=True)
    (install_dir / "pipeline" / "run_all.py").write_text("old", encoding="utf-8")
    bin_name = "khmer-dub-studio.exe" if updater.sys.platform.startswith("win") else "khmer-dub-studio"
    (install_dir / bin_name).write_bytes(b"OLD")

    src_stage = tmp_path / "stage_src" / "khmer-dub-studio-v0.3.11-linux-x86_64"
    (src_stage / "pipeline").mkdir(parents=True)
    (src_stage / "pipeline" / "run_all.py").write_text("new", encoding="utf-8")
    (src_stage / bin_name).write_bytes(b"NEW")
    archive_file = tmp_path / "update_prog.tar.gz"
    with tarfile.open(archive_file, "w:gz") as tf:
        tf.add(src_stage, arcname=src_stage.name)

    def fake_download(url: str, filename: str | None = None, progress_cb=None) -> Path:
        if progress_cb is not None:
            progress_cb({"stage": "download", "downloaded": 500, "total": 1000, "percent": 50.0, "speed_bps": 1000, "message": "Downloading…"})
            progress_cb({"stage": "download", "downloaded": 1000, "total": 1000, "percent": 100.0, "speed_bps": 1000, "message": "Downloading…"})
        return archive_file

    monkeypatch.setattr(updater, "download_update_archive", fake_download)
    events: list[dict[str, object]] = []
    res = updater.apply_release_update(
        url="https://github.com/horrorbringer/khmmer-dubbing-gpui/releases/download/v0.3.11/update.tar.gz",
        install_dir=install_dir,
        progress_cb=events.append,
    )
    assert res["ok"] is True
    stages = [e["stage"] for e in events]
    assert "download" in stages
    assert "extract" in stages
    assert "install" in stages
    assert stages[-1] == "done"
    assert events[-1]["percent"] == 100.0
