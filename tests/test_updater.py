"""Tests for GitHub Releases updater helper."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from pipeline import updater


def test_parse_semver_and_check_latest_release(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert updater.parse_semver("v0.2.1") > updater.parse_semver("0.1.9")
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
                "tag_name": "v0.2.0",
                "html_url": "https://github.com/horrorbringer/khmer-dubbing/releases/tag/v0.2.0",
                "body": "Faster TTS & Timeline UI",
                "assets": [
                    {
                        "name": "Khmer Dubbing_0.2.0_x64-setup.exe",
                        "size": 123456,
                        "browser_download_url": "https://github.com/horrorbringer/khmer-dubbing/releases/download/v0.2.0/Khmer.Dubbing_0.2.0_x64-setup.exe",
                    }
                ],
            },
        ),
    )

    code = updater.main(["check", "--current-version", "0.1.0", "--json"])
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["update_available"] is True
    assert out["latest_version"] == "0.2.0"
    assert out["asset_name"] == "Khmer Dubbing_0.2.0_x64-setup.exe"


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
            yield b"MZ_FAKE_SETUP_EXE"

    monkeypatch.setattr(httpx, "stream", lambda *_args, **_kwargs: FakeStream())
    monkeypatch.setattr(updater.tempfile, "gettempdir", lambda: str(tmp_path))

    out_path = updater.download_update_installer(
        "https://github.com/horrorbringer/khmer-dubbing/releases/download/v0.2.0/setup.exe",
        filename="Khmer-setup.exe",
    )
    assert out_path.is_file()
    assert out_path.read_bytes() == b"MZ_FAKE_SETUP_EXE"
