"""Transcript translation helpers with swappable backends."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

DEFAULT_NLLB_REPO = "JustFrederik/nllb-200-distilled-600M-ct2-int8"

MYMEMORY_LANG_MAP: dict[str, str] = {
    "en": "en-US",
    "km": "km-KH",
    "zh": "zh-CN",
    "ja": "ja-JP",
    "ko": "ko-KR",
    "th": "th-TH",
    "vi": "vi-VN",
    "fr": "fr-FR",
    "es": "es-ES",
    "de": "de-DE",
    "id": "id-ID",
    "ms": "ms-MY",
    "lo": "lo-LA",
    "my": "my-MM",
    "ru": "ru-RU",
}

NLLB_LANG_MAP: dict[str, str] = {
    "en": "eng_Latn",
    "km": "khm_Khmr",
    "zh": "zho_Hans",
    "ja": "jpn_Jpan",
    "ko": "kor_Hang",
    "th": "tha_Thai",
    "vi": "vie_Latn",
    "fr": "fra_Latn",
    "es": "spa_Latn",
    "de": "deu_Latn",
    "id": "ind_Latn",
    "ms": "zsm_Latn",
    "lo": "lao_Laoo",
    "my": "mya_Mymr",
    "ru": "rus_Cyrl",
}


def normalize_mymemory_lang(lang: str) -> str:
    """Convert short ISO codes (e.g. 'en', 'km') into MyMemory locale codes."""
    cleaned = lang.strip()
    if cleaned.lower() == "auto":
        raise ValueError(
            "MyMemory backend requires an explicit source language (e.g. --source-lang en)."
        )
    if "-" in cleaned:
        return cleaned
    return MYMEMORY_LANG_MAP.get(cleaned.lower(), cleaned)


def normalize_nllb_lang(lang: str) -> str:
    """Convert short ISO codes (e.g. 'en', 'km') into Flores-200 NLLB codes."""
    cleaned = lang.strip()
    if cleaned.lower() == "auto":
        raise ValueError(
            "NLLB backend requires an explicit source language (e.g. --source-lang en)."
        )
    if "_" in cleaned:
        return cleaned
    mapped = NLLB_LANG_MAP.get(cleaned.lower())
    if mapped is None:
        raise ValueError(
            f"Unknown short language code '{lang}' for NLLB. "
            "Pass a Flores-200 code directly (e.g. eng_Latn, khm_Khmr)."
        )
    return mapped


def _with_rate_limit(
    fn: Callable[[str], Any],
    min_interval: float = 0.25,
    retries: int = 2,
) -> Callable[[str], str]:
    """Throttle online MT calls and retry briefly on transient rate-limit errors."""
    last_call = 0.0

    def _wrapped(text: str) -> str:
        nonlocal last_call
        for attempt in range(retries + 1):
            elapsed = time.monotonic() - last_call
            if last_call > 0.0 and elapsed < min_interval:
                time.sleep(min_interval - elapsed)
            last_call = time.monotonic()
            try:
                return str(fn(text) or "").strip()
            except Exception as exc:
                msg = str(exc).lower()
                is_transient = (
                    "too many requests" in msg
                    or "429" in msg
                    or "timed out" in msg
                    or "timeout" in msg
                    or isinstance(exc, TimeoutError)
                )
                if is_transient and attempt < retries:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise
        return ""

    return _wrapped


def _mymemory_translate_factory(
    source_lang: str, target_lang: str
) -> Callable[[str], str]:
    """Build a callable using deep-translator's MyMemoryTranslator."""
    from deep_translator import MyMemoryTranslator

    src = normalize_mymemory_lang(source_lang)
    tgt = normalize_mymemory_lang(target_lang)
    translator = MyMemoryTranslator(source=src, target=tgt)
    return _with_rate_limit(translator.translate, min_interval=0.2)


def _google_translate_factory(
    source_lang: str, target_lang: str
) -> Callable[[str], str]:
    """Build a callable using deep-translator's GoogleTranslator."""
    from deep_translator import GoogleTranslator

    translator = GoogleTranslator(source=source_lang, target=target_lang)
    return _with_rate_limit(translator.translate, min_interval=0.35)


@lru_cache(maxsize=2)
def _load_nllb_components(
    model_repo: str = DEFAULT_NLLB_REPO,
) -> tuple[Any, Any]:
    """Download/load CTranslate2 NLLB translator and SentencePiece processor."""
    import ctranslate2
    import sentencepiece as spm
    from huggingface_hub import snapshot_download

    try:
        model_dir = Path(snapshot_download(repo_id=model_repo, local_files_only=True))
    except Exception:
        model_dir = Path(snapshot_download(repo_id=model_repo))
    sp = spm.SentencePieceProcessor(
        model_file=str(model_dir / "sentencepiece.bpe.model")
    )
    intra_threads = max(2, min(8, os.cpu_count() or 4))
    translator = ctranslate2.Translator(
        str(model_dir),
        device="cpu",
        compute_type="int8",
        intra_threads=intra_threads,
    )
    return translator, sp


def _nllb_translate_factory(
    source_lang: str, target_lang: str
) -> Callable[[str], str]:
    """Build an offline callable using CTranslate2 NLLB-200 (int8 CPU)."""
    src = normalize_nllb_lang(source_lang)
    tgt = normalize_nllb_lang(target_lang)
    translator, sp = _load_nllb_components()

    def _translate(text: str) -> str:
        tokens = [src] + sp.encode(text, out_type=str) + ["</s>"]
        results = translator.translate_batch([tokens], target_prefix=[[tgt]])
        out_tokens = results[0].hypotheses[0]
        if out_tokens and out_tokens[0] == tgt:
            out_tokens = out_tokens[1:]
        return str(sp.decode(out_tokens)).strip()

    return _translate


def _translate_indices_nllb(
    segments: list[dict[str, Any]],
    target_indices: list[int],
    source_lang: str,
    target_lang: str,
    glossary: dict[str, str] | None,
) -> dict[int, str]:
    """Translate requested segment indices in CTranslate2 GPU/CPU batches."""
    src = normalize_nllb_lang(source_lang)
    tgt = normalize_nllb_lang(target_lang)
    translator, sp = _load_nllb_components()

    results: dict[int, str] = {}
    pending: list[tuple[int, str, list[tuple[str, str, str]]]] = []
    for idx in target_indices:
        seg = segments[idx]
        source_text = str(seg.get("source_text") or seg.get("text") or "").strip()
        if not source_text:
            results[idx] = ""
            continue
        if glossary:
            prepared, replacements = _prepare_with_glossary(source_text, glossary)
        else:
            prepared, replacements = source_text, []
        pending.append((idx, prepared, replacements))

    encoded_pending: list[tuple[int, list[str], list[tuple[str, str, str]]]] = [
        (idx, [src] + sp.encode(prepared, out_type=str) + ["</s>"], replacements)
        for idx, prepared, replacements in pending
    ]
    # Sort by token length so short lines aren't padded to long lines inside a batch.
    encoded_pending.sort(key=lambda item: len(item[1]))

    chunk_size = 32
    for pos in range(0, len(encoded_pending), chunk_size):
        chunk = encoded_pending[pos : pos + chunk_size]
        token_batches = [item[1] for item in chunk]
        try:
            batch_out = translator.translate_batch(
                token_batches,
                target_prefix=[[tgt]] * len(chunk),
                beam_size=1,
            )
        except TypeError:
            batch_out = translator.translate_batch(
                token_batches,
                target_prefix=[[tgt]] * len(chunk),
            )
        for (idx, _tokens, replacements), res in zip(chunk, batch_out):
            out_tokens = res.hypotheses[0]
            if out_tokens and out_tokens[0] == tgt:
                out_tokens = out_tokens[1:]
            raw_km = str(sp.decode(out_tokens)).strip()
            restored = (
                _restore_glossary(raw_km, replacements) if replacements else raw_km
            )
            results[idx] = (
                polish_khmer_translation(restored)
                if _is_khmer_target(target_lang)
                else restored
            )
    return results


LLM_TONE_INSTRUCTIONS: dict[str, str] = {
    "conversational": (
        "Natural, warm spoken Cambodian Khmer like a real movie/drama dub — idiomatic, "
        "expressive, and fluent with natural pronouns (ខ្ញុំ/បង/អូន/គាត់/នាង) and spoken particles (ណា, ហ្នឹង, មែនទេ, បាទ/ចាស). "
        "Never translate word-for-word."
    ),
    "casual": (
        "Relaxed, lively everyday spoken Khmer suitable for vlogs, reels, and casual conversation — "
        "short, punchy, and natural like friends talking."
    ),
    "formal": (
        "Polite, clear, well-structured Khmer suitable for narration, documentaries, news, and tutorials — "
        "smooth, authoritative, and easy to read on screen."
    ),
    "concise": (
        "Short, punchy natural spoken Khmer phrasing that captures the exact meaning in fewer syllables "
        "so it fits tight dubbing time slots without rushing."
    ),
}


def _resolve_llm_config(llm_config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Merge explicit LLM settings with KHMER_DUB_LLM_CONFIG and env key fallbacks."""
    merged: dict[str, Any] = {}
    env_raw = os.environ.get("KHMER_DUB_LLM_CONFIG", "").strip()
    if env_raw:
        parsed_env = json.loads(env_raw)
        if isinstance(parsed_env, dict):
            merged.update(parsed_env)
    if llm_config:
        merged.update({k: v for k, v in llm_config.items() if v is not None})

    provider = str(merged.get("provider") or "gemini").strip().lower()
    if provider not in {"gemini", "openai", "ollama"}:
        raise ValueError(
            f"Unsupported LLM provider '{provider}'. Expected gemini, openai, or ollama."
        )

    default_urls = {
        "gemini": "https://generativelanguage.googleapis.com/v1beta",
        "openai": "https://api.openai.com/v1",
        "ollama": "http://localhost:11434/v1",
    }
    default_models = {
        "gemini": "gemini-2.5-flash",
        "openai": "gpt-4o-mini",
        "ollama": "gemma3:4b",
    }

    base_url = str(merged.get("base_url") or default_urls[provider]).strip().rstrip("/")
    model = str(merged.get("model") or default_models[provider]).strip()
    api_key = str(
        merged.get("api_key")
        or os.environ.get("KHMER_DUB_LLM_API_KEY")
        or (
            os.environ.get("GEMINI_API_KEY")
            if provider == "gemini"
            else os.environ.get("OPENAI_API_KEY")
        )
        or ""
    ).strip()

    if provider == "gemini" and not api_key:
        raise ValueError(
            "Gemini LLM translation requires an API key (Settings -> AI LLM Translation)."
        )
    if (
        provider == "openai"
        and not api_key
        and base_url.startswith("https://api.openai.com")
    ):
        raise ValueError(
            "OpenAI LLM translation requires an API key (Settings -> AI LLM Translation)."
        )
    if not model:
        raise ValueError("LLM translation requires a model name.")

    tone = str(merged.get("tone") or "conversational").strip().lower()
    if tone not in LLM_TONE_INSTRUCTIONS:
        tone = "conversational"

    batch_size = max(1, min(30, int(merged.get("batch_size") or 12)))
    return {
        "provider": provider,
        "base_url": base_url,
        "model": model,
        "api_key": api_key,
        "tone": tone,
        "batch_size": batch_size,
    }


def _extract_llm_error(resp: Any) -> str:
    try:
        data = resp.json()
        err = data.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
        if err:
            return str(err)
    except Exception:
        pass
    return (resp.text or f"HTTP {resp.status_code}").strip()[:300]


_TRANSIENT_LLM_STATUS_CODES = {429, 500, 502, 503, 504}
DEFAULT_GEMINI_FALLBACK_MODEL = "gemini-2.5-flash"


def _retry_delay_seconds(attempt: int, resp: Any | None = None) -> float:
    """Compute bounded exponential backoff, honoring numeric Retry-After when present."""
    if resp is not None:
        headers = getattr(resp, "headers", None)
        if headers:
            raw_after = headers.get("retry-after") or headers.get("Retry-After")
            if raw_after is not None:
                try:
                    return max(0.5, min(15.0, float(str(raw_after).strip())))
                except ValueError:
                    pass
    return min(12.0, 2.0 * (2**attempt))


def _post_llm_with_retries(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_seconds: float = 120.0,
    retries: int = 3,
) -> Any:
    """POST to an LLM endpoint with retries on timeouts and transient errors."""
    import httpx

    timeout = httpx.Timeout(timeout_seconds, connect=20.0)
    for attempt in range(retries + 1):
        try:
            resp = httpx.post(url, headers=headers, json=payload, timeout=timeout)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            if attempt < retries:
                print(
                    f"[translate] LLM request retry {attempt + 1}/{retries} ({exc})...",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(_retry_delay_seconds(attempt))
                continue
            raise RuntimeError(f"LLM request failed after retries: {exc}") from exc

        if resp.status_code in _TRANSIENT_LLM_STATUS_CODES and attempt < retries:
            print(
                f"[translate] LLM HTTP {resp.status_code}; retry {attempt + 1}/{retries}...",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(_retry_delay_seconds(attempt, resp=resp))
            continue
        return resp

    raise RuntimeError("LLM request failed without a response.")  # pragma: no cover


def _call_llm_chat(system_prompt: str, user_prompt: str, cfg: dict[str, Any]) -> str:
    """Call Gemini REST or OpenAI-compatible / Ollama chat completions via httpx."""
    if cfg["provider"] == "gemini":
        url = f"{cfg['base_url']}/models/{cfg['model']}:generateContent"
        headers = {
            "x-goog-api-key": cfg["api_key"],
            "Content-Type": "application/json",
        }
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "temperature": 0.2,
            },
        }
        resp = _post_llm_with_retries(url, headers=headers, payload=payload, timeout_seconds=120.0)
        if (
            resp.status_code in {429, 503}
            and cfg["model"] != DEFAULT_GEMINI_FALLBACK_MODEL
        ):
            print(
                f"[translate] Gemini model '{cfg['model']}' overloaded (HTTP {resp.status_code}); "
                f"trying fallback model '{DEFAULT_GEMINI_FALLBACK_MODEL}'...",
                file=sys.stderr,
                flush=True,
            )
            fallback_url = f"{cfg['base_url']}/models/{DEFAULT_GEMINI_FALLBACK_MODEL}:generateContent"
            resp = _post_llm_with_retries(
                fallback_url, headers=headers, payload=payload, timeout_seconds=120.0, retries=1
            )
        if resp.status_code >= 400:
            hint = (
                " Try again shortly, switch Gemini model in Settings -> AI LLM Translation, "
                "or switch Translate to Google Translate / NLLB-200."
                if resp.status_code in {429, 503}
                else ""
            )
            raise RuntimeError(
                f"Gemini LLM error ({resp.status_code}): {_extract_llm_error(resp)}{hint}"
            )
        data = resp.json()
        candidates = data.get("candidates") or []
        parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
        text = "".join(str(p.get("text") or "") for p in parts).strip()
        if not text:
            raise RuntimeError("Gemini returned an empty response.")
        return text

    url = f"{cfg['base_url']}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if cfg["api_key"]:
        headers["Authorization"] = f"Bearer {cfg['api_key']}"
    payload = {
        "model": cfg["model"],
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    resp = _post_llm_with_retries(url, headers=headers, payload=payload, timeout_seconds=120.0)
    if resp.status_code >= 400:
        raise RuntimeError(f"LLM API error ({resp.status_code}): {_extract_llm_error(resp)}")
    data = resp.json()
    choices = data.get("choices") or []
    message = choices[0].get("message") or {} if choices else {}
    text = str(message.get("content") or "").strip()
    if not text:
        raise RuntimeError("LLM returned an empty completion.")
    return text


def _parse_llm_translations(raw_text: str, expected_len: int) -> list[str]:
    """Parse JSON translations array returned by the LLM."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    parsed = json.loads(cleaned)
    if isinstance(parsed, dict):
        items = parsed.get("translations")
        if items is None:
            items = parsed.get("lines")
    elif isinstance(parsed, list):
        items = parsed
    else:
        raise ValueError("LLM response JSON must be an object or array.")

    if not isinstance(items, list) or len(items) != expected_len:
        raise ValueError(
            f"Expected {expected_len} translation(s), got {len(items) if isinstance(items, list) else type(items).__name__}."
        )

    out: list[str] = []
    for item in items:
        if isinstance(item, dict):
            out.append(str(item.get("km_text") or item.get("text") or "").strip())
        else:
            out.append(str(item or "").strip())
    return out


_THAI_SCRIPT_RE = re.compile(r"[\u0E00-\u0E7F]")
_KHMER_SCRIPT_RE = re.compile(r"[\u1780-\u17FF]")
_SPEAKER_PREFIX_RE = re.compile(r"^(?:\[?\s*SPEAKER_\d+\s*\]?\s*[:：\-]\s*)", re.IGNORECASE)
LLM_CACHE_VERSION = "v3_khmer_dub_polish"


def polish_khmer_translation(text: str) -> str:
    """Clean and polish Khmer translation typography so subtitles & scripts look crisp."""
    out = str(text or "").replace("\ufeff", "").replace("\r\n", "\n").strip()
    if not out:
        return ""

    # Collapse multi-line MT/LLM outputs into a single clean subtitle/dubbing line.
    out = re.sub(r"\s*\n+\s*", " ", out).strip()
    # Strip accidental echoed speaker prefix like "SPEAKER_00: ..."
    out = _SPEAKER_PREFIX_RE.sub("", out).strip()
    # Strip balanced outer quotes added by MT/LLM (e.g. "...", “...”, 「...」)
    for open_q, close_q in (('"', '"'), ("“", "”"), ("「", "」"), ("『", "』")):
        if len(out) >= 2 and out.startswith(open_q) and out.endswith(close_q):
            inner = out[1:-1].strip()
            if inner and open_q not in inner:
                out = inner

    # Only apply Khmer-specific punctuation & spacing rules when Khmer script is present.
    if not _KHMER_SCRIPT_RE.search(out):
        return out

    # Replace leaked CJK / fullwidth punctuation with crisp Khmer-compatible punctuation.
    out = (
        out.replace("。", "។")
        .replace("？", "?")
        .replace("！", "!")
        .replace("，", ", ")
        .replace("、", ", ")
        .replace("：", ": ")
        .replace("（", "(")
        .replace("）", ")")
        .replace("…", "...")
    )
    # Remove stray zero-width joiners/non-joiners that break subtitle font shaping.
    out = out.replace("\u200c", "").replace("\u200d", "")
    out = re.sub(r"\u200b+", "\u200b", out)

    # Convert standalone sentence-ending ASCII period after Khmer text into Khmer khan (។).
    # Preserves decimals (3.5) and ellipses (...).
    out = re.sub(r"(?<=[\u1780-\u17FF])\.(?!\.)(?=\s|$)", "។", out)

    # Remove awkward spaces before Khmer/sentence punctuation and normalize spaces after.
    out = re.sub(r"\s+([។៕!?៖,;:])", r"\1", out)
    out = re.sub(r"([។!?])(?=[\u1780-\u17FF])", r"\1 ", out)

    # Collapse duplicate terminal punctuation (e.g. ។។ -> ។, ??? -> ?, !!! -> !).
    out = re.sub(r"។{2,}", "។", out)
    out = re.sub(r"\?{2,}", "?", out)
    out = re.sub(r"!{2,}", "!", out)

    out = re.sub(r"[ \t]{2,}", " ", out).strip()
    return out


def _has_thai_script(texts: list[str]) -> bool:
    """Return True if any translated line contains Thai Unicode script."""
    return any(bool(_THAI_SCRIPT_RE.search(item)) for item in texts if item)


def _is_khmer_target(target_lang: str) -> bool:
    return target_lang.strip().lower() in {"km", "khmer"}


def _translate_batch_with_llm(
    batch_entries: list[dict[str, Any]],
    prev_context: list[dict[str, Any]],
    source_lang: str,
    target_lang: str,
    cfg: dict[str, Any],
    strict_khmer_retry: bool = False,
    next_context: list[dict[str, Any]] | None = None,
) -> list[str]:
    tone_desc = LLM_TONE_INSTRUCTIONS[cfg["tone"]]
    src_label = "auto-detected source language" if source_lang == "auto" else source_lang
    khmer_target = _is_khmer_target(target_lang)
    target_desc = (
        "Khmer language (ភាសាខ្មែរ, language code 'km') written strictly in Khmer Unicode script (U+1780–U+17FF)"
        if khmer_target
        else f"natural spoken language code '{target_lang}'"
    )
    khmer_rule = (
        "\n5. CRITICAL: Write strictly in Cambodian Khmer (ភាសាខ្មែរ). NEVER use Thai script (ภาษาไทย), Lao, Burmese, or Chinese characters."
        "\n6. DUBBING & SUBTITLE CRAFT: Make every line sound like authentic spoken Cambodian dialogue (never robotic word-for-word MT). "
        "Use `previous_context` and `upcoming_context` to keep pronouns, relationships, and split sentences flowing smoothly across lines. "
        "Respect `speaker_gender` when provided (e.g. male 'បាទ', female 'ចាស'). "
        "Keep length balanced for `slot_seconds` (~12–16 Khmer chars/sec) and use clean Khmer punctuation (។, ?, !) with no markdown, quotes, or speaker prefixes."
        if khmer_target
        else ""
    )
    retry_note = (
        "\nCORRECTION: Your previous response leaked Thai script. Rewrite every line purely in Cambodian Khmer script (ភាសាខ្មែរ) with zero Thai characters."
        if strict_khmer_retry and khmer_target
        else ""
    )
    system_prompt = (
        f"You are an expert video dubbing scriptwriter and translator translating {src_label} into {target_desc}.\n"
        f"Style requirement: {tone_desc}\n"
        "Rules:\n"
        "1. Translate ONLY the requested `lines` in exact order (never include context lines in the output).\n"
        "2. Keep any placeholder tokens like GLOSS0TERM, GLOSS1TERM completely unchanged inside the translated sentence.\n"
        "3. Keep spoken length practical for voice-over dubbing slots.\n"
        '4. Reply ONLY with valid JSON: {"translations": ["line 1", "line 2", ...]} matching the exact number of input lines.'
        f"{khmer_rule}{retry_note}"
    )

    lines_payload = []
    for entry in batch_entries:
        row: dict[str, Any] = {
            "speaker": entry["speaker"],
            "slot_seconds": entry["slot_seconds"],
            "text": entry["prepared_text"],
        }
        if entry.get("gender"):
            row["speaker_gender"] = entry["gender"]
        lines_payload.append(row)

    user_payload: dict[str, Any] = {"lines": lines_payload}
    if prev_context:
        user_payload["previous_context"] = [
            {
                "speaker": ctx.get("speaker", "SPEAKER_00"),
                "source_text": str(ctx.get("source_text") or ctx.get("text") or "").strip(),
                "km_text": str(ctx.get("km_text") or "").strip(),
            }
            for ctx in prev_context
        ]
    if next_context:
        user_payload["upcoming_context"] = [
            {
                "speaker": ctx.get("speaker", "SPEAKER_00"),
                "source_text": str(ctx.get("source_text") or ctx.get("text") or "").strip(),
            }
            for ctx in next_context
            if str(ctx.get("source_text") or ctx.get("text") or "").strip()
        ]

    try:
        raw = _call_llm_chat(system_prompt, json.dumps(user_payload, ensure_ascii=False), cfg)
    except Exception as exc:
        msg = str(exc).lower()
        is_timeout = "timed out" in msg or "timeout" in msg or "timeout" in type(exc).__name__.lower()
        if is_timeout and len(batch_entries) > 1:
            print(
                f"[translate] Batch of {len(batch_entries)} line(s) timed out; splitting into smaller batches...",
                file=sys.stderr,
                flush=True,
            )
            mid = len(batch_entries) // 2
            left = _translate_batch_with_llm(
                batch_entries[:mid], prev_context, source_lang, target_lang, cfg
            )
            right_context = (
                list(prev_context)
                + [
                    {
                        "speaker": entry["speaker"],
                        "source_text": entry["prepared_text"],
                        "km_text": km,
                    }
                    for entry, km in zip(batch_entries[:mid], left)
                ]
            )[-2:]
            right = _translate_batch_with_llm(
                batch_entries[mid:], right_context, source_lang, target_lang, cfg
            )
            return left + right
        raise

    try:
        parsed_lines = _parse_llm_translations(raw, expected_len=len(batch_entries))
    except Exception:
        if len(batch_entries) == 1:
            stripped = raw.strip()
            if not stripped.startswith("{") and not stripped.startswith("["):
                parsed_lines = [stripped]
            else:
                raise
        else:
            single_results: list[str] = []
            for entry in batch_entries:
                single_results.extend(
                    _translate_batch_with_llm([entry], prev_context, source_lang, target_lang, cfg)
                )
            return single_results

    if khmer_target and _has_thai_script(parsed_lines):
        if not strict_khmer_retry:
            print(
                f"[translate] Detected Thai script in {cfg['model']} output; retrying strictly in Khmer (ភាសាខ្មែរ)...",
                file=sys.stderr,
                flush=True,
            )
            return _translate_batch_with_llm(
                batch_entries,
                prev_context,
                source_lang,
                target_lang,
                cfg,
                strict_khmer_retry=True,
            )
        if cfg["provider"] == "gemini" and cfg["model"] != DEFAULT_GEMINI_FALLBACK_MODEL:
            print(
                f"[translate] Model '{cfg['model']}' still produced Thai script; retrying batch with '{DEFAULT_GEMINI_FALLBACK_MODEL}'...",
                file=sys.stderr,
                flush=True,
            )
            fallback_cfg = {**cfg, "model": DEFAULT_GEMINI_FALLBACK_MODEL}
            return _translate_batch_with_llm(
                batch_entries,
                prev_context,
                source_lang,
                target_lang,
                fallback_cfg,
                strict_khmer_retry=True,
            )
        raise RuntimeError(
            f"LLM ({cfg['model']}) returned Thai script instead of Khmer. "
            "Switch Gemini model to gemini-2.5-flash in Settings -> AI LLM Translation, or use Google Translate."
        )

    return parsed_lines


def _llm_translate_factory(
    source_lang: str,
    target_lang: str,
    llm_config: dict[str, Any] | None = None,
) -> Callable[[str], str]:
    """Single-line callable adapter for the context-aware LLM backend."""
    cfg = _resolve_llm_config(llm_config)

    def _translate(text: str) -> str:
        results = _translate_batch_with_llm(
            batch_entries=[
                {
                    "speaker": "SPEAKER_00",
                    "slot_seconds": 0.0,
                    "prepared_text": text,
                }
            ],
            prev_context=[],
            source_lang=source_lang,
            target_lang=target_lang,
            cfg=cfg,
        )
        return results[0] if results else ""

    return _translate


def _llm_batch_cache_path(
    cache_dir: Path,
    cfg: dict[str, Any],
    source_lang: str,
    target_lang: str,
    chunk: list[dict[str, Any]],
    prev_context: list[dict[str, Any]],
) -> Path:
    """Compute a deterministic cache file path for one LLM translation batch."""
    key_payload = {
        "v": LLM_CACHE_VERSION,
        "provider": cfg["provider"],
        "base_url": cfg["base_url"],
        "model": cfg["model"],
        "tone": cfg["tone"],
        "source_lang": source_lang,
        "target_lang": target_lang,
        "lines": [
            {
                "speaker": entry["speaker"],
                "slot_seconds": entry["slot_seconds"],
                "text": entry["prepared_text"],
            }
            for entry in chunk
        ],
        "context": [
            {
                "source_text": str(ctx.get("source_text") or ctx.get("text") or "").strip(),
                "km_text": str(ctx.get("km_text") or "").strip(),
            }
            for ctx in prev_context
        ],
    }
    digest = hashlib.sha256(
        json.dumps(key_payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{digest}.json"


def _translate_indices_llm(
    segments: list[dict[str, Any]],
    target_indices: list[int],
    source_lang: str,
    target_lang: str,
    glossary: dict[str, str] | None,
    llm_config: dict[str, Any] | None,
    cache_dir: Path | None = None,
    speaker_genders: dict[str, str] | None = None,
) -> dict[int, str]:
    """Translate requested segment indices in context-aware batches via LLM."""
    cfg = _resolve_llm_config(llm_config)
    prepared_rows: list[dict[str, Any]] = []
    results: dict[int, str] = {}
    genders_map = speaker_genders or {}

    for idx in target_indices:
        seg = segments[idx]
        source_text = str(seg.get("source_text") or seg.get("text") or "").strip()
        if not source_text:
            results[idx] = ""
            continue
        if glossary:
            prepared, replacements = _prepare_with_glossary(source_text, glossary)
        else:
            prepared, replacements = source_text, []
        slot_seconds = round(
            max(0.0, float(seg.get("end", 0.0)) - float(seg.get("start", 0.0))),
            2,
        )
        speaker = str(seg.get("speaker") or "SPEAKER_00")
        prepared_rows.append(
            {
                "idx": idx,
                "speaker": speaker,
                "gender": genders_map.get(speaker) or seg.get("gender") or "",
                "slot_seconds": slot_seconds,
                "prepared_text": prepared,
                "replacements": replacements,
            }
        )

    batch_size = cfg["batch_size"]
    total_rows = len(prepared_rows)
    total_batches = max(1, (total_rows + batch_size - 1) // batch_size)
    if total_rows:
        print(
            f"[translate] Translating {total_rows} segment(s) with {cfg['provider']}/{cfg['model']} "
            f"({total_batches} batch(es), batch_size={batch_size})...",
            file=sys.stderr,
            flush=True,
        )
    khmer_target = _is_khmer_target(target_lang)
    for start_pos in range(0, total_rows, batch_size):
        chunk = prepared_rows[start_pos : start_pos + batch_size]
        batch_num = (start_pos // batch_size) + 1
        first_idx = chunk[0]["idx"]
        last_idx = chunk[-1]["idx"]
        prev_context = [
            {
                **segments[c_idx],
                "km_text": results.get(c_idx, segments[c_idx].get("km_text", "")),
            }
            for c_idx in range(max(0, first_idx - 3), first_idx)
        ]
        next_context = [
            segments[c_idx]
            for c_idx in range(last_idx + 1, min(len(segments), last_idx + 3))
        ]

        cache_file = (
            _llm_batch_cache_path(
                cache_dir=cache_dir,
                cfg=cfg,
                source_lang=source_lang,
                target_lang=target_lang,
                chunk=chunk,
                prev_context=prev_context,
            )
            if cache_dir is not None
            else None
        )
        translated_texts: list[str] | None = None
        from_cache = False
        if cache_file is not None and cache_file.is_file():
            try:
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                if (
                    isinstance(cached, list)
                    and len(cached) == len(chunk)
                    and all(isinstance(x, str) for x in cached)
                    and not (khmer_target and _has_thai_script(cached))
                ):
                    translated_texts = cached
                    from_cache = True
            except Exception:
                translated_texts = None

        if translated_texts is None:
            print(
                f"[translate] LLM batch {batch_num}/{total_batches} ({len(chunk)} line(s))...",
                file=sys.stderr,
                flush=True,
            )
            translated_texts = _translate_batch_with_llm(
                batch_entries=chunk,
                prev_context=prev_context,
                source_lang=source_lang,
                target_lang=target_lang,
                cfg=cfg,
                next_context=next_context,
            )
            if cache_file is not None:
                try:
                    cache_file.write_text(
                        json.dumps(translated_texts, ensure_ascii=False),
                        encoding="utf-8",
                    )
                except Exception:
                    pass

        for entry, raw_km in zip(chunk, translated_texts):
            km_text = (
                _restore_glossary(raw_km, entry["replacements"])
                if entry["replacements"]
                else raw_km
            )
            if khmer_target:
                km_text = polish_khmer_translation(km_text)
            results[entry["idx"]] = km_text

        first_line_num = start_pos + 1
        last_line_num = start_pos + len(chunk)
        preview = (results.get(chunk[0]["idx"], "") or "").replace("\n", " ")[:48]
        tag = " [cached]" if from_cache else ""
        print(
            f"[translate] Batch {batch_num}/{total_batches} done{tag} "
            f"(lines {first_line_num}-{last_line_num}) -> {preview}",
            file=sys.stderr,
            flush=True,
        )

    if total_rows:
        print(
            f"[translate] Translation finished: {total_rows}/{total_rows} segment(s) ready.",
            file=sys.stderr,
            flush=True,
        )
    return results


BACKENDS: dict[str, Callable[[str, str], Callable[[str], str]]] = {
    "google": _google_translate_factory,
    "llm": _llm_translate_factory,
    "mymemory": _mymemory_translate_factory,
    "nllb": _nllb_translate_factory,
}


def create_translator(
    backend: str = "nllb",
    source_lang: str = "en",
    target_lang: str = "km",
    llm_config: dict[str, Any] | None = None,
) -> Callable[[str], str]:
    """Create a text-translation callable for the requested backend."""
    if backend == "llm":
        return _llm_translate_factory(source_lang, target_lang, llm_config=llm_config)
    factory = BACKENDS.get(backend)
    if factory is None:
        supported = ", ".join(sorted(BACKENDS))
        raise ValueError(
            f"Unsupported translation backend '{backend}'. Supported: {supported}."
        )
    return factory(source_lang, target_lang)


def _prepare_with_glossary(
    text: str,
    glossary: dict[str, str],
) -> tuple[str, list[tuple[str, str, str]]]:
    """Replace matched glossary terms with stable placeholder tokens before MT."""
    if not text or not glossary:
        return text, []

    entries = sorted(
        (
            (str(src).strip(), str(dst).strip())
            for src, dst in glossary.items()
            if str(src).strip() and str(dst).strip()
        ),
        key=lambda item: len(item[0]),
        reverse=True,
    )
    if not entries:
        return text, []

    working = text
    replacements: list[tuple[str, str, str]] = []
    for idx, (src_term, dst_term) in enumerate(entries):
        if re.fullmatch(r"[A-Za-z0-9_ ]+", src_term):
            pattern = re.compile(rf"(?<!\w){re.escape(src_term)}(?!\w)", re.IGNORECASE)
        else:
            pattern = re.compile(re.escape(src_term))
        if pattern.search(working):
            token = f"GLOSS{idx}TERM"
            working = pattern.sub(token, working)
            replacements.append((token, src_term, dst_term))
    return working, replacements


def _restore_glossary(
    translated_text: str,
    replacements: list[tuple[str, str, str]],
) -> str:
    """Restore glossary placeholder tokens (or remaining literal terms) into Khmer."""
    out = translated_text
    for token, src_term, dst_term in replacements:
        out = re.sub(re.escape(token), lambda _m: dst_term, out, flags=re.IGNORECASE)
        if re.fullmatch(r"[A-Za-z0-9_ ]+", src_term):
            out = re.sub(
                rf"(?<!\w){re.escape(src_term)}(?!\w)",
                lambda _m: dst_term,
                out,
                flags=re.IGNORECASE,
            )
        else:
            out = out.replace(src_term, dst_term)
    return out


def _translate_line(
    source_text: str,
    translate_fn: Callable[[str], str],
    glossary: dict[str, str] | None = None,
    target_lang: str = "km",
) -> str:
    """Translate a single line while honoring optional glossary terms."""
    if not source_text:
        return ""
    if glossary:
        prepared, replacements = _prepare_with_glossary(source_text, glossary)
        raw_km = translate_fn(prepared)
        restored = _restore_glossary(raw_km, replacements)
    else:
        restored = translate_fn(source_text)
    return polish_khmer_translation(restored) if _is_khmer_target(target_lang) else restored


def translate_segments(
    segments: list[dict[str, Any]],
    source_lang: str = "en",
    target_lang: str = "km",
    backend: str = "nllb",
    translator_fn: Callable[[str], str] | None = None,
    glossary: dict[str, str] | None = None,
    llm_config: dict[str, Any] | None = None,
    cache_dir: Path | None = None,
    speaker_genders: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Translate transcript segments while preserving start, end, and speaker."""
    if backend == "llm" and translator_fn is None:
        all_indices = list(range(len(segments)))
        llm_results = _translate_indices_llm(
            segments=segments,
            target_indices=all_indices,
            source_lang=source_lang,
            target_lang=target_lang,
            glossary=glossary,
            llm_config=llm_config,
            cache_dir=cache_dir,
            speaker_genders=speaker_genders,
        )
        return [
            {
                "start": seg["start"],
                "end": seg["end"],
                "speaker": seg.get("speaker", "SPEAKER_00"),
                "source_text": str(seg.get("text", "")).strip(),
                "km_text": llm_results.get(idx, ""),
            }
            for idx, seg in enumerate(segments)
        ]

    if backend == "nllb" and translator_fn is None:
        ordered_targets = list(range(len(segments)))
        nllb_results = _translate_indices_nllb(
            segments=segments,
            target_indices=ordered_targets,
            source_lang=source_lang,
            target_lang=target_lang,
            glossary=glossary,
        )
        return [
            {
                "start": seg["start"],
                "end": seg["end"],
                "speaker": seg.get("speaker", "SPEAKER_00"),
                "source_text": str(seg.get("source_text") or seg.get("text") or "").strip(),
                "km_text": nllb_results[idx] if idx in nllb_results else str(seg.get("km_text", "")),
            }
            for idx, seg in enumerate(segments)
        ]

    translate = translator_fn or create_translator(
        backend=backend,
        source_lang=source_lang,
        target_lang=target_lang,
    )

    print(
        f"[translate] Translating {len(segments)} segment(s) via {backend} ({source_lang} -> {target_lang})...",
        file=sys.stderr,
        flush=True,
    )
    translated: list[dict[str, Any]] = []
    for idx, seg in enumerate(segments):
        source_text = str(seg.get("text", "")).strip()
        km_text = _translate_line(
            source_text, translate, glossary=glossary, target_lang=target_lang
        )
        translated.append(
            {
                "start": seg["start"],
                "end": seg["end"],
                "speaker": seg.get("speaker", "SPEAKER_00"),
                "source_text": source_text,
                "km_text": km_text,
            }
        )
        if len(segments) >= 5 and ((idx + 1) % 5 == 0 or idx + 1 == len(segments)):
            print(
                f"[translate] Translated {idx + 1}/{len(segments)} segment(s)...",
                file=sys.stderr,
                flush=True,
            )
    return translated


def _merge_retranslated_segments(
    segments: list[dict[str, Any]],
    km_by_index: dict[int, str],
) -> list[dict[str, Any]]:
    """Update Khmer text in place while keeping per-line settings (rate, pitch, etc.)."""
    updated: list[dict[str, Any]] = []
    for idx, seg in enumerate(segments):
        merged = dict(seg)
        merged["start"] = seg["start"]
        merged["end"] = seg["end"]
        merged["speaker"] = seg.get("speaker", "SPEAKER_00")
        merged["source_text"] = str(
            seg.get("source_text") or seg.get("text") or ""
        ).strip()
        merged["km_text"] = (
            km_by_index[idx] if idx in km_by_index else str(seg.get("km_text") or "")
        )
        updated.append(merged)
    return updated


def retranslate_segments(
    segments: list[dict[str, Any]],
    source_lang: str = "en",
    target_lang: str = "km",
    backend: str = "nllb",
    translator_fn: Callable[[str], str] | None = None,
    glossary: dict[str, str] | None = None,
    indices: list[int] | None = None,
    llm_config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Re-translate existing segments (all or specific indices) without re-running ASR."""
    target_indices: set[int] | None = set(indices) if indices is not None else None
    ordered_targets = (
        [i for i in range(len(segments)) if i in target_indices]
        if target_indices is not None
        else list(range(len(segments)))
    )

    if backend == "llm" and translator_fn is None:
        llm_results = _translate_indices_llm(
            segments=segments,
            target_indices=ordered_targets,
            source_lang=source_lang,
            target_lang=target_lang,
            glossary=glossary,
            llm_config=llm_config,
        )
        return _merge_retranslated_segments(segments, llm_results)

    if backend == "nllb" and translator_fn is None:
        nllb_results = _translate_indices_nllb(
            segments=segments,
            target_indices=ordered_targets,
            source_lang=source_lang,
            target_lang=target_lang,
            glossary=glossary,
        )
        return _merge_retranslated_segments(segments, nllb_results)

    translate = translator_fn or create_translator(
        backend=backend,
        source_lang=source_lang,
        target_lang=target_lang,
    )

    if ordered_targets:
        print(
            f"[translate] Re-translating {len(ordered_targets)} segment(s) via {backend} "
            f"({source_lang} -> {target_lang})...",
            file=sys.stderr,
            flush=True,
        )

    km_by_index: dict[int, str] = {}
    failures: list[tuple[int, Exception]] = []
    for done, idx in enumerate(ordered_targets, start=1):
        seg = segments[idx]
        source_text = str(seg.get("source_text") or seg.get("text") or "").strip()
        try:
            km_by_index[idx] = _translate_line(
                source_text, translate, glossary=glossary, target_lang=target_lang
            )
        except Exception as exc:  # keep other lines moving on a transient failure
            failures.append((idx, exc))
        if len(ordered_targets) >= 5 and (
            done % 5 == 0 or done == len(ordered_targets)
        ):
            print(
                f"[translate] Re-translated {done}/{len(ordered_targets)} segment(s)...",
                file=sys.stderr,
                flush=True,
            )

    if failures and len(failures) == len(ordered_targets):
        # Nothing succeeded: surface the first real error instead of a silent no-op.
        raise failures[0][1]

    if failures:
        failed_lines = ", ".join(str(idx + 1) for idx, _ in failures[:5])
        more = "" if len(failures) <= 5 else f" (+{len(failures) - 5} more)"
        print(
            f"[translate] Warning: kept existing Khmer text for {len(failures)} "
            f"line(s) that failed: {failed_lines}{more}",
            file=sys.stderr,
            flush=True,
        )

    return _merge_retranslated_segments(segments, km_by_index)


def translate_transcript_data(
    transcript_data: dict[str, Any],
    source_lang: str | None = None,
    target_lang: str = "km",
    backend: str = "nllb",
    translator_fn: Callable[[str], str] | None = None,
    glossary: dict[str, str] | None = None,
    llm_config: dict[str, Any] | None = None,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Translate a loaded M1 transcript payload into an M2 Khmer payload."""
    if "segments" not in transcript_data or not isinstance(
        transcript_data["segments"], list
    ):
        raise ValueError("Transcript JSON must contain a 'segments' list.")

    resolved_source = source_lang or transcript_data.get("language") or "auto"
    raw_genders = transcript_data.get("speaker_genders")
    speaker_genders_map = (
        {str(k): str(v) for k, v in raw_genders.items()}
        if isinstance(raw_genders, dict)
        else None
    )
    segments = translate_segments(
        transcript_data["segments"],
        source_lang=resolved_source,
        target_lang=target_lang,
        backend=backend,
        translator_fn=translator_fn,
        glossary=glossary,
        llm_config=llm_config,
        cache_dir=cache_dir,
        speaker_genders=speaker_genders_map,
    )

    payload: dict[str, Any] = {
        "source_video": transcript_data.get("source_video"),
        "source_language": resolved_source,
        "target_language": target_lang,
        "duration": transcript_data.get("duration", 0.0),
        "translator_backend": backend,
        "segments": segments,
    }
    speaker_genders = transcript_data.get("speaker_genders")
    if isinstance(speaker_genders, dict) and speaker_genders:
        payload["speaker_genders"] = speaker_genders
    speaker_pitches = transcript_data.get("speaker_pitches")
    if isinstance(speaker_pitches, dict) and speaker_pitches:
        payload["speaker_pitches"] = speaker_pitches
    return payload
