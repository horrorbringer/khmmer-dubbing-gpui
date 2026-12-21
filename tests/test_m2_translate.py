"""Tests for Milestone 2 (transcript.json -> translated_km.json)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pipeline import m2_translate, retranslate, translate


def test_create_translator_rejects_unknown_backend() -> None:
    with pytest.raises(ValueError, match="Unsupported translation backend"):
        translate.create_translator(backend="nonexistent")


def test_normalize_language_codes() -> None:
    assert translate.normalize_mymemory_lang("en") == "en-US"
    assert translate.normalize_mymemory_lang("km") == "km-KH"
    assert translate.normalize_mymemory_lang("en-GB") == "en-GB"
    with pytest.raises(ValueError, match="explicit source language"):
        translate.normalize_mymemory_lang("auto")

    assert translate.normalize_nllb_lang("en") == "eng_Latn"
    assert translate.normalize_nllb_lang("km") == "khm_Khmr"
    assert translate.normalize_nllb_lang("fra_Latn") == "fra_Latn"
    with pytest.raises(ValueError, match="explicit source language"):
        translate.normalize_nllb_lang("auto")


def test_nllb_backend_token_format(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeSP:
        def encode(self, text: str, out_type: type[str] = str) -> list[str]:
            assert text == "Hello"
            return ["▁Hello"]

        def decode(self, tokens: list[str]) -> str:
            assert tokens == ["▁សួស្តី"]
            return "សួស្តី"

    class FakeTranslator:
        def translate_batch(
            self,
            source: list[list[str]],
            target_prefix: list[list[str]],
        ) -> list[object]:
            assert source == [["eng_Latn", "▁Hello", "</s>"]]
            assert target_prefix == [["khm_Khmr"]]

            class Res:
                hypotheses = [["khm_Khmr", "▁សួស្តី"]]

            return [Res()]

    monkeypatch.setattr(
        translate,
        "_load_nllb_components",
        lambda **_kwargs: (FakeTranslator(), FakeSP()),
    )

    fn = translate.create_translator(backend="nllb", source_lang="en", target_lang="km")
    assert fn("Hello") == "សួស្តី"


def test_translate_segments_nllb_translates_every_segment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    segments = [
        {"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00", "text": "Hello"},
        {"start": 1.0, "end": 2.0, "speaker": "SPEAKER_01", "text": "World"},
    ]
    seen: dict[str, list[int]] = {}

    def fake_nllb(
        *,
        segments: list[dict[str, object]],
        target_indices: list[int],
        source_lang: str,
        target_lang: str,
        glossary: dict[str, str] | None = None,
    ) -> dict[int, str]:
        seen["targets"] = list(target_indices)
        return {0: "សួស្តី", 1: "ពិភពលោក"}

    monkeypatch.setattr(translate, "_translate_indices_nllb", fake_nllb)

    result = translate.translate_segments(
        segments,
        source_lang="en",
        target_lang="km",
        backend="nllb",
    )

    assert seen["targets"] == [0, 1]
    assert [row["km_text"] for row in result] == ["សួស្តី", "ពិភពលោក"]


def test_translate_segments_preserves_timestamps_and_skips_empty() -> None:
    calls: list[str] = []

    def fake_translate(text: str) -> str:
        calls.append(text)
        return f"KM:{text}"

    segments = [
        {"start": 0.0, "end": 1.5, "speaker": "SPEAKER_00", "text": "Hello."},
        {"start": 1.5, "end": 2.0, "speaker": "SPEAKER_00", "text": "   "},
    ]

    result = translate.translate_segments(segments, translator_fn=fake_translate)
    assert calls == ["Hello."]
    assert result == [
        {
            "start": 0.0,
            "end": 1.5,
            "speaker": "SPEAKER_00",
            "source_text": "Hello.",
            "km_text": "KM:Hello.",
        },
        {
            "start": 1.5,
            "end": 2.0,
            "speaker": "SPEAKER_00",
            "source_text": "",
            "km_text": "",
        },
    ]


def test_translate_transcript_data_requires_segments_list() -> None:
    with pytest.raises(ValueError, match="'segments' list"):
        translate.translate_transcript_data({"language": "en"})


def test_m2_cli_missing_input(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = m2_translate.main([str(tmp_path / "missing.json")])
    assert code == 1
    assert "Transcript file not found" in capsys.readouterr().err


def test_m2_cli_end_to_end_with_mock_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    transcript_path = tmp_path / "transcript.json"
    out_path = tmp_path / "out" / "translated_km.json"
    transcript_path.write_text(
        json.dumps(
            {
                "source_video": "demo.mp4",
                "language": "en",
                "duration": 5.0,
                "segments": [
                    {
                        "start": 0.0,
                        "end": 5.0,
                        "speaker": "SPEAKER_00",
                        "text": "Welcome to Khmer dubbing.",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        translate,
        "_translate_indices_nllb",
        lambda *, target_indices, **_kwargs: {
            idx: "សូមស្វាគមន៍មកកាន់ការបញ្ចូលសំឡេងជាភាសាខ្មែរ។"
            for idx in target_indices
        },
    )

    code = m2_translate.main([str(transcript_path), "-o", str(out_path)])
    assert code == 0
    assert out_path.is_file()

    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["source_video"] == "demo.mp4"
    assert data["source_language"] == "en"
    assert data["target_language"] == "km"
    assert data["translator_backend"] == "nllb"
    assert data["segments"][0]["source_text"] == "Welcome to Khmer dubbing."
    assert data["segments"][0]["km_text"] == "សូមស្វាគមន៍មកកាន់ការបញ្ចូលសំឡេងជាភាសាខ្មែរ។"

    stdout = capsys.readouterr().out
    assert "Translated 1 segment(s)" in stdout


def test_translate_segments_applies_glossary_and_m2_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_inputs: list[str] = []

    def fake_translate(text: str) -> str:
        seen_inputs.append(text)
        return text.replace("Hello", "សួស្តី")

    segments = [
        {"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00", "text": "Hello Xiao Ming"},
    ]
    translated = translate.translate_segments(
        segments,
        translator_fn=fake_translate,
        glossary={"Xiao Ming": "សៀវមីង"},
    )
    assert "Xiao Ming" not in seen_inputs[0]
    assert translated[0]["km_text"] == "សួស្តី សៀវមីង"

    transcript_path = tmp_path / "transcript.json"
    out_path = tmp_path / "translated.json"
    transcript_path.write_text(
        json.dumps({"language": "en", "duration": 2.0, "segments": segments}),
        encoding="utf-8",
    )
    monkeypatch.setattr(translate, "create_translator", lambda **_kwargs: fake_translate)
    code = m2_translate.main(
        [
            str(transcript_path),
            "-o",
            str(out_path),
            "--backend",
            "mymemory",
            "--glossary",
            '{"Xiao Ming":"សៀវមីង"}',
        ]
    )
    assert code == 0
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["segments"][0]["km_text"] == "សួស្តី សៀវមីង"


def test_retranslate_segments_partial_and_glossary() -> None:
    def fake_translate(text: str) -> str:
        return f"KM:{text}"

    segments = [
        {
            "start": 0.0,
            "end": 1.5,
            "speaker": "SPEAKER_00",
            "source_text": "Hello Xiao Ming",
            "km_text": "OLD_0",
        },
        {
            "start": 1.5,
            "end": 3.0,
            "speaker": "SPEAKER_01",
            "source_text": "Good morning",
            "km_text": "KEEP_1",
        },
    ]

    partial = translate.retranslate_segments(
        segments,
        translator_fn=fake_translate,
        glossary={"Xiao Ming": "សៀវមីង"},
        indices=[0],
    )
    assert partial[0]["km_text"] == "KM:Hello សៀវមីង"
    assert partial[1]["km_text"] == "KEEP_1"

    all_updated = translate.retranslate_segments(
        [{"start": 0.0, "end": 1.0, "text": "Hi there", "km_text": "OLD"}],
        translator_fn=fake_translate,
    )
    assert all_updated[0]["source_text"] == "Hi there"
    assert all_updated[0]["km_text"] == "KM:Hi there"


def test_retranslate_preserves_per_line_settings() -> None:
    def fake_translate(text: str) -> str:
        return f"KM:{text}"

    segments = [
        {
            "start": 0.0,
            "end": 1.5,
            "speaker": "SPEAKER_00",
            "source_text": "Hello",
            "km_text": "OLD_0",
            "rate": 12,
            "pitch": -30,
        },
        {
            "start": 1.5,
            "end": 3.0,
            "speaker": "SPEAKER_01",
            "source_text": "Goodbye",
            "km_text": "OLD_1",
            "rate": -5,
            "pitch": 20,
        },
    ]

    updated = translate.retranslate_segments(segments, translator_fn=fake_translate)
    assert [seg["km_text"] for seg in updated] == ["KM:Hello", "KM:Goodbye"]
    assert updated[0]["rate"] == 12
    assert updated[0]["pitch"] == -30
    assert updated[1]["rate"] == -5
    assert updated[1]["pitch"] == 20

    partial = translate.retranslate_segments(
        segments, translator_fn=fake_translate, indices=[0]
    )
    assert partial[0]["km_text"] == "KM:Hello"
    assert partial[1]["km_text"] == "OLD_1"
    assert partial[1]["rate"] == -5
    assert partial[1]["pitch"] == 20


def test_retranslate_keeps_going_when_one_line_fails() -> None:
    calls: list[str] = []

    def flaky_translate(text: str) -> str:
        calls.append(text)
        if text == "boom":
            raise RuntimeError("network down")
        return f"KM:{text}"

    segments = [
        {"start": 0.0, "end": 1.0, "source_text": "one", "km_text": "OLD_1"},
        {"start": 1.0, "end": 2.0, "source_text": "boom", "km_text": "OLD_2"},
        {"start": 2.0, "end": 3.0, "source_text": "three", "km_text": "OLD_3"},
    ]

    updated = translate.retranslate_segments(segments, translator_fn=flaky_translate)
    assert [seg["km_text"] for seg in updated] == ["KM:one", "OLD_2", "KM:three"]
    assert calls == ["one", "boom", "three"]

    def always_fail(_text: str) -> str:
        raise RuntimeError("all down")

    with pytest.raises(RuntimeError, match="all down"):
        translate.retranslate_segments(segments, translator_fn=always_fail)


def test_retranslate_cli_writes_selected_indices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fake_translate(text: str) -> str:
        return text.replace("Hello", "សួស្តី")

    translated_path = tmp_path / "translated_km.json"
    translated_path.write_text(
        json.dumps(
            {
                "source_language": "auto",
                "target_language": "km",
                "translation_backend": "mymemory",
                "segments": [
                    {
                        "start": 0.0,
                        "end": 1.5,
                        "speaker": "SPEAKER_00",
                        "source_text": "Hello Xiao Ming",
                        "km_text": "OLD_0",
                    },
                    {
                        "start": 1.5,
                        "end": 3.0,
                        "speaker": "SPEAKER_00",
                        "source_text": "Goodbye",
                        "km_text": "KEEP_1",
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    seen_calls: list[dict[str, object]] = []

    def fake_create_translator(**kwargs: object):
        seen_calls.append(kwargs)
        return fake_translate

    monkeypatch.setattr(translate, "create_translator", fake_create_translator)

    code = retranslate.main(
        [
            "--translated-json",
            str(translated_path),
            "--backend",
            "google",
            "--glossary",
            '{"Xiao Ming":"សៀវមីង"}',
            "--indices",
            "0",
            "--json",
        ]
    )
    assert code == 0
    assert seen_calls == [
        {"backend": "google", "source_lang": "en", "target_lang": "km"}
    ]

    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["retranslated_indices"] == [0]
    assert cli_out["segments"][0]["km_text"] == "សួស្តី សៀវមីង"
    assert cli_out["segments"][1]["km_text"] == "KEEP_1"

    saved = json.loads(translated_path.read_text(encoding="utf-8"))
    assert saved["translation_backend"] == "google"
    assert saved["source_language"] == "en"
    assert saved["segments"][0]["km_text"] == "សួស្តី សៀវមីង"
    assert saved["segments"][1]["km_text"] == "KEEP_1"


def test_llm_backend_context_batches_glossary_and_selective_retranslate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    captured_requests: list[dict[str, object]] = []

    class FakeResponse:
        def __init__(self, status_code: int, payload: dict[str, object]) -> None:
            self.status_code = status_code
            self._payload = payload
            self.text = json.dumps(payload)

        def json(self) -> dict[str, object]:
            return self._payload

    def fake_post(url: str, headers=None, json=None, timeout=None):  # noqa: A002
        captured_requests.append({"url": url, "headers": headers, "json": json})
        user_content = json["messages"][1]["content"] if "messages" in json else json["contents"][0]["parts"][0]["text"]
        import json as _json

        parsed_user = _json.loads(user_content)
        lines = parsed_user["lines"]
        translations = [f"KM({item['speaker']}): {item['text']}" for item in lines]
        if "candidates" in str(url) or ":generateContent" in url:
            return FakeResponse(
                200,
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"text": _json.dumps({"translations": translations})}
                                ]
                            }
                        }
                    ]
                },
            )
        return FakeResponse(
            200,
            {
                "choices": [
                    {
                        "message": {
                            "content": _json.dumps({"translations": translations})
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr(httpx, "post", fake_post)

    # Full translate via Gemini REST with glossary + tone
    segs = [
        {"start": 0.0, "end": 1.5, "speaker": "SPEAKER_00", "text": "Hi Xiao Ming"},
        {"start": 1.5, "end": 3.0, "speaker": "SPEAKER_01", "text": "Welcome home"},
    ]
    translated = translate.translate_segments(
        segs,
        source_lang="en",
        target_lang="km",
        backend="llm",
        glossary={"Xiao Ming": "សៀវមីង"},
        llm_config={
            "provider": "gemini",
            "api_key": "test-gemini-key",
            "model": "gemini-2.5-flash",
            "tone": "concise",
        },
    )
    assert len(captured_requests) == 1
    assert captured_requests[0]["headers"]["x-goog-api-key"] == "test-gemini-key"
    assert ":generateContent" in str(captured_requests[0]["url"])
    assert translated[0]["km_text"] == "KM(SPEAKER_00): Hi សៀវមីង"
    assert translated[1]["km_text"] == "KM(SPEAKER_01): Welcome home"

    # Selective re-translate of index 1 via Ollama includes previous_context from index 0
    monkeypatch.setenv(
        "KHMER_DUB_LLM_CONFIG",
        json.dumps({"provider": "ollama", "model": "gemma3:4b"}),
    )
    updated = translate.retranslate_segments(
        translated,
        source_lang="en",
        target_lang="km",
        backend="llm",
        indices=[1],
    )
    assert len(captured_requests) == 2
    ollama_req = captured_requests[1]
    assert str(ollama_req["url"]).endswith("/chat/completions")
    ollama_user = json.loads(ollama_req["json"]["messages"][1]["content"])
    assert len(ollama_user["previous_context"]) == 1
    assert ollama_user["previous_context"][0]["source_text"] == "Hi Xiao Ming"
    assert updated[0]["km_text"] == "KM(SPEAKER_00): Hi សៀវមីង"
    assert updated[1]["km_text"] == "KM(SPEAKER_01): Welcome home"

    with pytest.raises(ValueError, match="requires an API key"):
        translate._resolve_llm_config({"provider": "gemini", "api_key": ""})


def test_llm_retries_read_timeout_and_splits_slow_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    monkeypatch.setattr(translate.time, "sleep", lambda _secs: None)

    class FakeResponse:
        def __init__(self, status_code: int, payload: dict[str, object]) -> None:
            self.status_code = status_code
            self._payload = payload
            self.text = json.dumps(payload)

        def json(self) -> dict[str, object]:
            return self._payload

    # 1) Single-attempt ReadTimeout recovers on retry
    calls = 0

    def flaky_post(url: str, headers=None, json=None, timeout=None):  # noqa: A002
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ReadTimeout("The read operation timed out")
        return FakeResponse(
            200,
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": '{"translations": ["សួស្តី"]}'}
                            ]
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr(httpx, "post", flaky_post)
    out = translate.translate_segments(
        [{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00", "text": "Hello"}],
        backend="llm",
        llm_config={"provider": "gemini", "api_key": "test-key"},
    )
    assert calls == 2
    assert out[0]["km_text"] == "សួស្តី"

    # 2) Multi-line batch that keeps timing out splits into halves and succeeds
    batch_sizes_seen: list[int] = []

    def batch_timeout_post(url: str, headers=None, json=None, timeout=None):  # noqa: A002
        import json as _json

        user_content = json["contents"][0]["parts"][0]["text"]
        lines = _json.loads(user_content)["lines"]
        batch_sizes_seen.append(len(lines))
        if len(lines) > 1:
            raise httpx.ReadTimeout("The read operation timed out")
        return FakeResponse(
            200,
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": _json.dumps(
                                        {"translations": [f"KM:{lines[0]['text']}"]}
                                    )
                                }
                            ]
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr(httpx, "post", batch_timeout_post)
    out_split = translate.translate_segments(
        [
            {"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00", "text": "Line 1"},
            {"start": 1.0, "end": 2.0, "speaker": "SPEAKER_00", "text": "Line 2"},
        ],
        backend="llm",
        llm_config={"provider": "gemini", "api_key": "test-key"},
    )
    assert [seg["km_text"] for seg in out_split] == ["KM:Line 1", "KM:Line 2"]
    assert 2 in batch_sizes_seen
    assert batch_sizes_seen.count(1) == 2


def test_rate_limit_wrapper_retries_timeouts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(translate.time, "sleep", lambda _secs: None)
    attempts = 0

    def flaky_fn(text: str) -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise TimeoutError("The read operation timed out")
        return f"km:{text}"

    wrapped = translate._with_rate_limit(flaky_fn, min_interval=0.0, retries=2)
    assert wrapped("hi") == "km:hi"
    assert attempts == 2


def test_gemini_503_overload_falls_back_to_default_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    monkeypatch.setattr(translate.time, "sleep", lambda _secs: None)
    urls_called: list[str] = []

    class FakeResponse:
        def __init__(self, status_code: int, payload: dict[str, object]) -> None:
            self.status_code = status_code
            self._payload = payload
            self.text = json.dumps(payload)
            self.headers: dict[str, str] = {}

        def json(self) -> dict[str, object]:
            return self._payload

    def fake_post(url: str, headers=None, json=None, timeout=None):  # noqa: A002
        urls_called.append(str(url))
        if "gemini-3.8-flash" in str(url):
            return FakeResponse(
                503,
                {"error": {"message": "This model is currently experiencing high demand."}},
            )
        return FakeResponse(
            200,
            {
                "candidates": [
                    {"content": {"parts": [{"text": '{"translations": ["សួស្តី"]}'}]}}
                ]
            },
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    out = translate.translate_segments(
        [{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00", "text": "Hello"}],
        backend="llm",
        llm_config={
            "provider": "gemini",
            "api_key": "test-key",
            "model": "gemini-3.8-flash",
        },
    )
    assert out[0]["km_text"] == "សួស្តី"
    assert any("gemini-3.8-flash" in u for u in urls_called)
    assert any("gemini-2.5-flash" in u for u in urls_called)


def test_llm_rejects_thai_script_and_retries_in_khmer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    calls = 0

    class FakeResponse:
        def __init__(self, status_code: int, payload: dict[str, object]) -> None:
            self.status_code = status_code
            self._payload = payload
            self.text = json.dumps(payload)
            self.headers: dict[str, str] = {}

        def json(self) -> dict[str, object]:
            return self._payload

    def fake_post(url: str, headers=None, json=None, timeout=None):  # noqa: A002
        nonlocal calls
        calls += 1
        if calls == 1:
            # First attempt leaks Thai characters
            return FakeResponse(
                200,
                {
                    "candidates": [
                        {"content": {"parts": [{"text": '{"translations": ["สวัสดีครับ"]}'}]}}
                    ]
                },
            )
        return FakeResponse(
            200,
            {
                "candidates": [
                    {"content": {"parts": [{"text": '{"translations": ["សួស្តី"]}'}]}}
                ]
            },
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    out = translate.translate_segments(
        [{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00", "text": "你好"}],
        source_lang="zh",
        target_lang="km",
        backend="llm",
        llm_config={"provider": "gemini", "api_key": "test-key", "model": "gemini-3.5-flash-lite"},
    )
    assert calls == 2
    assert out[0]["km_text"] == "សួស្តី"


def test_llm_batch_cache_reuses_completed_batches_after_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx

    monkeypatch.setattr(translate.time, "sleep", lambda _secs: None)
    cache_dir = tmp_path / "llm_cache"
    batch_calls: list[str] = []
    fail_second = True

    class FakeResponse:
        def __init__(self, status_code: int, payload: dict[str, object]) -> None:
            self.status_code = status_code
            self._payload = payload
            self.text = json.dumps(payload)
            self.headers: dict[str, str] = {}

        def json(self) -> dict[str, object]:
            return self._payload

    def fake_post(url: str, headers=None, json=None, timeout=None):  # noqa: A002
        import json as _json

        user_content = json["contents"][0]["parts"][0]["text"]
        first_text = _json.loads(user_content)["lines"][0]["text"]
        batch_calls.append(first_text)
        if first_text == "Line B" and fail_second:
            return FakeResponse(503, {"error": {"message": "temporary spike"}})
        return FakeResponse(
            200,
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": _json.dumps({"translations": [f"KM:{first_text}"]})}
                            ]
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    segs = [
        {"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00", "text": "Line A"},
        {"start": 1.0, "end": 2.0, "speaker": "SPEAKER_00", "text": "Line B"},
    ]
    cfg = {
        "provider": "gemini",
        "api_key": "test-key",
        "model": "gemini-2.5-flash",
        "batch_size": 1,
    }

    with pytest.raises(RuntimeError, match="503"):
        translate.translate_segments(
            segs, backend="llm", llm_config=cfg, cache_dir=cache_dir
        )
    assert "Line A" in batch_calls

    batch_calls.clear()
    fail_second = False
    out = translate.translate_segments(
        segs, backend="llm", llm_config=cfg, cache_dir=cache_dir
    )
    # Line A was served from cache; only Line B hit the API
    assert batch_calls == ["Line B"]
    assert [s["km_text"] for s in out] == ["KM:Line A", "KM:Line B"]


def test_polish_khmer_translation_cleans_punctuation_quotes_and_prefixes() -> None:
    assert (
        translate.polish_khmer_translation('SPEAKER_00: "សួស្តី ។  មែន ទេ ？"')
        == "សួស្តី។ មែន ទេ?"
    )
    assert translate.polish_khmer_translation("「អរគុណច្រើន ！！」") == "អរគុណច្រើន!"
    assert translate.polish_khmer_translation("ខ្ញុំទៅផ្ទះ.") == "ខ្ញុំទៅផ្ទះ។"
    assert translate.polish_khmer_translation("តម្លៃ 3.5 ដុល្លារ.") == "តម្លៃ 3.5 ដុល្លារ។"
    # Pure ASCII strings remain untouched
    assert translate.polish_khmer_translation("KM:Hello.") == "KM:Hello."


def test_llm_translation_sends_upcoming_context_gender_and_polishes_khmer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx
    import json as _json

    captured_payloads: list[dict[str, object]] = []

    class FakeResp:
        status_code = 200
        headers: dict[str, str] = {}

        def __init__(self, body: dict[str, object]) -> None:
            self._body = body

        def json(self) -> dict[str, object]:
            return self._body

    def fake_post(_url: str, *, json: dict[str, object], **_kwargs: object) -> FakeResp:
        raw_user = json["contents"][0]["parts"][0]["text"]  # type: ignore[index]
        user_obj = _json.loads(raw_user)
        captured_payloads.append(user_obj)
        n = len(user_obj["lines"])
        return FakeResp(
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": _json.dumps(
                                        {
                                            "translations": [
                                                ' "បាទ សួស្តី ។" ' for _ in range(n)
                                            ]
                                        }
                                    )
                                }
                            ]
                        }
                    }
                ]
            }
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    transcript = {
        "language": "zh",
        "duration": 6.0,
        "speaker_genders": {"SPEAKER_00": "male", "SPEAKER_01": "female"},
        "segments": [
            {"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00", "text": "你好"},
            {"start": 2.0, "end": 4.0, "speaker": "SPEAKER_01", "text": "你去哪儿"},
        ],
    }
    cfg = {
        "provider": "gemini",
        "api_key": "test-key",
        "model": "gemini-2.5-flash",
        "batch_size": 1,
    }
    result = translate.translate_transcript_data(
        transcript, backend="llm", llm_config=cfg
    )
    assert captured_payloads[0]["lines"][0]["speaker_gender"] == "male"  # type: ignore[index]
    assert captured_payloads[0]["upcoming_context"][0]["source_text"] == "你去哪儿"  # type: ignore[index]
    assert captured_payloads[1]["lines"][0]["speaker_gender"] == "female"  # type: ignore[index]
    assert result["segments"][0]["km_text"] == "បាទ សួស្តី។"


def test_llm_config_quota_saver_defaults_and_camel_case_compat() -> None:
    cfg = translate._resolve_llm_config(
        {
            "provider": "gemini",
            "apiKey": "camel-key",
            "baseUrl": "https://example.test/v1beta/",
            "batchSize": 50,
            "minRequestIntervalSec": 4.5,
        }
    )
    assert cfg["api_key"] == "camel-key"
    assert cfg["base_url"] == "https://example.test/v1beta"
    assert cfg["batch_size"] == 50
    assert cfg["min_request_interval_sec"] == 4.5

    default_cfg = translate._resolve_llm_config({"provider": "gemini", "api_key": "k"})
    assert default_cfg["batch_size"] == 35
    assert default_cfg["min_request_interval_sec"] == 0.0


def test_plan_llm_batches_prefers_natural_pause_and_sentence_end() -> None:
    # 12 lines with target batch_size=8; natural scene pause + period at index 6 -> 7
    rows = []
    t = 0.0
    for i in range(12):
        start = t
        end = start + 1.0
        rows.append(
            {
                "idx": i,
                "start": start,
                "end": end,
                "speaker": "SPEAKER_00" if i <= 6 else "SPEAKER_01",
                "prepared_text": "Sentence end." if i == 6 else "continuing thought",
            }
        )
        t = end + (1.8 if i == 6 else 0.1)

    batches = translate._plan_llm_batches(rows, batch_size=8)
    assert len(batches) == 2
    assert [r["idx"] for r in batches[0]] == [0, 1, 2, 3, 4, 5, 6]
    assert [r["idx"] for r in batches[1]] == [7, 8, 9, 10, 11]


def test_llm_response_mismatch_bisects_instead_of_single_line_fanout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx
    import json as _json

    seen_sizes: list[int] = []
    captured_schemas: list[object] = []

    class FakeResp:
        status_code = 200
        headers: dict[str, str] = {}

        def __init__(self, body: dict[str, object]) -> None:
            self._body = body

        def json(self) -> dict[str, object]:
            return self._body

    def fake_post(_url: str, *, json: dict[str, object], **_kwargs: object) -> FakeResp:
        gen_cfg = json.get("generationConfig", {})
        if isinstance(gen_cfg, dict):
            captured_schemas.append(gen_cfg.get("responseSchema"))
        user_obj = _json.loads(json["contents"][0]["parts"][0]["text"])  # type: ignore[index]
        n = len(user_obj["lines"])
        seen_sizes.append(n)
        if n == 4:
            # Return wrong count to trigger recovery split
            payload = {"translations": ["only-one"]}
        else:
            payload = {"translations": [f"KM:{row['text']}" for row in user_obj["lines"]]}
        return FakeResp({"candidates": [{"content": {"parts": [{"text": _json.dumps(payload)}]}}]})

    monkeypatch.setattr(httpx, "post", fake_post)
    segs = [
        {"start": float(i), "end": float(i + 1), "speaker": "SPEAKER_00", "text": f"L{i}"}
        for i in range(4)
    ]
    out = translate.translate_segments(
        segs,
        backend="llm",
        llm_config={"provider": "gemini", "api_key": "k", "batch_size": 4},
    )
    assert [s["km_text"] for s in out] == ["KM:L0", "KM:L1", "KM:L2", "KM:L3"]
    # 4 -> bisected to 2 + 2 (never 1 + 1 + 1 + 1)
    assert seen_sizes == [4, 2, 2]
    assert all(isinstance(s, dict) and "translations" in s.get("properties", {}) for s in captured_schemas)


def test_llm_context_line_cache_reuses_lines_across_batch_size_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx
    import json as _json

    calls = 0

    class FakeResp:
        status_code = 200
        headers: dict[str, str] = {}

        def __init__(self, body: dict[str, object]) -> None:
            self._body = body

        def json(self) -> dict[str, object]:
            return self._body

    def fake_post(_url: str, *, json: dict[str, object], **_kwargs: object) -> FakeResp:
        nonlocal calls
        calls += 1
        user_obj = _json.loads(json["contents"][0]["parts"][0]["text"])  # type: ignore[index]
        payload = {"translations": [f"KM:{row['text']}" for row in user_obj["lines"]]}
        return FakeResp({"candidates": [{"content": {"parts": [{"text": _json.dumps(payload)}]}}]})

    monkeypatch.setattr(httpx, "post", fake_post)
    segs = [
        {"start": float(i), "end": float(i + 1), "speaker": "SPEAKER_00", "text": f"Line {i}"}
        for i in range(4)
    ]
    cache_dir = tmp_path / "llm_cache"
    out1 = translate.translate_segments(
        segs,
        backend="llm",
        llm_config={"provider": "gemini", "api_key": "k", "batch_size": 2},
        cache_dir=cache_dir,
    )
    assert calls == 2

    # Switch batch_size from 2 -> 4: context-aware line cache should satisfy all 4 with 0 calls
    out2 = translate.translate_segments(
        segs,
        backend="llm",
        llm_config={"provider": "gemini", "api_key": "k", "batch_size": 4},
        cache_dir=cache_dir,
    )
    assert calls == 2
    assert [s["km_text"] for s in out2] == [s["km_text"] for s in out1]


def test_llm_rpm_pacing_sleeps_between_uncached_batches_and_skips_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx
    import json as _json

    slept: list[float] = []
    now_t = [100.0]
    monkeypatch.setattr(translate, "_LAST_LLM_REQUEST_AT", 0.0)
    monkeypatch.setattr(translate.time, "monotonic", lambda: now_t[0])

    def fake_sleep(sec: float) -> None:
        slept.append(sec)
        now_t[0] += sec

    monkeypatch.setattr(translate.time, "sleep", fake_sleep)

    class FakeResp:
        status_code = 200
        headers: dict[str, str] = {}

        def __init__(self, body: dict[str, object]) -> None:
            self._body = body

        def json(self) -> dict[str, object]:
            return self._body

    def fake_post(_url: str, *, json: dict[str, object], **_kwargs: object) -> FakeResp:
        user_obj = _json.loads(json["contents"][0]["parts"][0]["text"])  # type: ignore[index]
        payload = {"translations": [f"KM:{row['text']}" for row in user_obj["lines"]]}
        return FakeResp({"candidates": [{"content": {"parts": [{"text": _json.dumps(payload)}]}}]})

    monkeypatch.setattr(httpx, "post", fake_post)
    segs = [
        {"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00", "text": "A"},
        {"start": 1.0, "end": 2.0, "speaker": "SPEAKER_00", "text": "B"},
    ]
    cache_dir = tmp_path / "pacing_cache"
    cfg = {
        "provider": "gemini",
        "api_key": "k",
        "batch_size": 1,
        "min_request_interval_sec": 4.5,
    }
    translate.translate_segments(segs, backend="llm", llm_config=cfg, cache_dir=cache_dir)
    assert len(slept) == 1
    assert slept[0] == pytest.approx(4.5, abs=0.1)

    # Re-run from cache: 0 sleeps
    slept.clear()
    translate.translate_segments(segs, backend="llm", llm_config=cfg, cache_dir=cache_dir)
    assert slept == []


def test_gemini_429_retry_info_delay_extraction() -> None:
    class Fake429:
        status_code = 429
        headers: dict[str, str] = {}

        def __init__(self, body: dict[str, object]) -> None:
            self._body = body
            self.text = json.dumps(body)

        def json(self) -> dict[str, object]:
            return self._body

    r1 = Fake429({"error": {"details": [{"retryDelay": "42s"}]}})
    assert translate._retry_delay_seconds(0, resp=r1) == pytest.approx(42.5)

    r2 = Fake429({"error": {"message": "Quota exceeded. Please retry in 31.5s."}})
    assert translate._retry_delay_seconds(0, resp=r2) == pytest.approx(32.0)

    r3 = Fake429({"error": {"details": [{"retryDelay": "180s"}]}})
    assert translate._retry_delay_seconds(0, resp=r3) == pytest.approx(65.0)


def test_llm_multi_provider_failover_switches_to_secondary_on_429(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx
    import json as _json

    monkeypatch.setattr(translate.time, "sleep", lambda _secs: None)
    called_urls: list[str] = []

    class FakeResp:
        def __init__(self, status_code: int, body: dict[str, object]) -> None:
            self.status_code = status_code
            self._body = body
            self.text = _json.dumps(body)
            self.headers: dict[str, str] = {}

        def json(self) -> dict[str, object]:
            return self._body

    def fake_post(url: str, *, headers=None, json=None, timeout=None):  # noqa: A002
        called_urls.append(str(url))
        if "generativelanguage.googleapis.com" in str(url):
            return FakeResp(429, {"error": {"message": "Quota exceeded"}})
        return FakeResp(
            200,
            {
                "choices": [
                    {
                        "message": {
                            "content": _json.dumps({"translations": ["សួស្តី"]})
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    out = translate.translate_segments(
        [{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00", "text": "Hello"}],
        backend="llm",
        llm_config={
            "provider": "gemini",
            "api_key": "gem-key",
            "model": "gemini-2.5-flash",
            "fallbacks": [
                {
                    "provider": "openai",
                    "base_url": "https://openrouter.ai/api/v1",
                    "model": "gpt-4o-mini",
                    "api_key": "or-key",
                }
            ],
        },
    )
    assert out[0]["km_text"] == "សួស្តី"
    assert any("generativelanguage.googleapis.com" in u for u in called_urls)
    assert any("openrouter.ai/api/v1/chat/completions" in u for u in called_urls)
