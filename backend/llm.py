"""Groq + Qwen LLM layer.

This module replaces the notebook's Hugging Face ``pipeline`` (which downloaded
``Qwen/Qwen2.5-Coder-7B-Instruct`` onto the machine) with the Groq cloud API:
nothing is downloaded locally. When no API key is configured, every function
falls back to its deterministic ``fallback`` value, which reproduces the
notebook's "offline rules" mode.

The API key can come from (in order of precedence)
  1. the frontend settings widget (POST /api/settings -> :func:`set_config`),
  2. the ``GROQ_API_KEY`` environment variable,
  3. a local, git-ignored file ``configs/.secrets.json`` (persisted so the key
     survives a server restart). The file stores only ``api_key`` + ``model``.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Callable

from groq import Groq

from . import config

# --------------------------------------------------------------------------
# runtime state
# --------------------------------------------------------------------------
_client: Groq | None = None            # Groq client, created lazily once a key exists
_model: str = config.DEFAULT_MODEL     # current Qwen model id on Groq
_from_env: bool = False                # True when the key came from the environment
_runtime_key: str = ""                 # key set from the UI (this session)
_last_error: str = ""                  # last Groq failure, surfaced in /api/settings
CALLS: dict = {"ok": 0, "failed": 0}   # recorded by the benchmark
SECRETS_PATH = os.path.join(config.ROOT, "configs", ".secrets.json")


def _load_secrets() -> dict:
    try:
        with open(SECRETS_PATH, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:  # noqa: BLE001 — missing/corrupt file means no persisted key
        return {}


def _save_secrets(api_key: str | None = None, model: str | None = None) -> None:
    data = _load_secrets()
    if api_key is not None:
        data["api_key"] = api_key
    if model is not None:
        data["model"] = model
    try:
        os.makedirs(os.path.dirname(SECRETS_PATH), exist_ok=True)
        with open(SECRETS_PATH, "w", encoding="utf-8") as fh:
            json.dump(data, fh)
    except Exception:  # noqa: BLE001 — persistence is best-effort
        pass


def _persisted_key() -> str:
    return str(_load_secrets().get("api_key", "") or "")


def _effective_key() -> str:
    if _runtime_key:
        return _runtime_key
    env = os.environ.get(config.API_KEY_ENV, "")
    if env:
        return env
    return _persisted_key()


def set_config(api_key: str | None = None, model: str | None = None) -> str:
    """(Re)configure the Groq client. Returns a human-readable status message."""
    global _client, _model, _runtime_key, _from_env
    if api_key:
        _runtime_key = api_key
        _from_env = False
        _save_secrets(api_key=api_key, model=_model)   # persist across restarts
    if model:
        _model = model.strip() or config.DEFAULT_MODEL
        _save_secrets(model=_model)
    key = _effective_key()
    _client = Groq(api_key=key) if key else None
    return f"Groq key set, model = {_model}" if is_configured() else "Groq not configured (offline rules mode)"


def get_settings() -> dict:
    """Snapshot used by GET /api/settings and the UI status badge."""
    key = _effective_key()
    source = "file" if _persisted_key() and not _runtime_key and not os.environ.get(config.API_KEY_ENV) else "env"
    return {
        "configured": bool(key),
        "override_from_env": bool(key) and not bool(_runtime_key) and bool(os.environ.get(config.API_KEY_ENV)),
        "key_source": "runtime" if _runtime_key else source,
        "model": _model,
        "provider": "groq",
        "message": "Groq connected" if is_configured() else "Offline rules mode",
        "error": _last_error or None,
    }


def clear_key() -> str:
    """Drop the UI-provided key and the persisted file (env var, if any, is kept)."""
    global _client, _runtime_key
    _runtime_key = ""
    try:
        if os.path.exists(SECRETS_PATH):
            os.remove(SECRETS_PATH)
    except Exception:  # noqa: BLE001
        pass
    env = os.environ.get(config.API_KEY_ENV, "")
    _client = Groq(api_key=env) if env else None
    return "Key cleared (persisted copy removed too)."


def is_configured() -> bool:
    return bool(_effective_key())


# --------------------------------------------------------------------------
# low-level completion
# --------------------------------------------------------------------------
def chat(prompt: str, max_tokens: int | None = None) -> str:
    """One completion from the Groq Qwen model. Raises on failure."""
    global _last_error
    if _client is None:
        set_config()  # (re)read the env var
    if _client is None:
        raise RuntimeError("Groq API key not configured")
    try:
        resp = _client.chat.completions.create(
            model=_model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens or config.LLM_MAX_TOKENS,
            temperature=config.LLM_TEMPERATURE,
            # Qwen 3.x reasons by default; turn it off so max_tokens goes to the answer
            extra_body={"reasoning_effort": "none"} if _model.startswith("qwen/") else None,
        )
        _last_error = ""
        CALLS["ok"] += 1
        text = resp.choices[0].message.content or ""
        return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    except Exception as exc:  # noqa: BLE001 — surfaced to the UI
        _last_error = f"{type(exc).__name__}: {exc}"
        CALLS["failed"] += 1
        raise


# --------------------------------------------------------------------------
# agent helpers (faithful ports of the notebook functions)
# --------------------------------------------------------------------------
def llm(prompt: str, fallback: dict, model: str | None = None) -> dict:
    """Ask the model for ONE JSON object; coerce keys to the fallback types.

    ``model`` is accepted for API compatibility with the notebook signature.
    Any parse/validation failure returns ``fallback`` unchanged.
    """
    if not is_configured():
        return fallback
    try:
        raw = chat(prompt + "\nReply with one JSON object only.")
        got = json.loads(re.search(r"\{.*\}", raw, re.S).group())
        return {k: got[k] if isinstance(got.get(k), type(v)) else v for k, v in fallback.items()}
    except Exception as exc:  # noqa: BLE001
        print("  LLM reply unusable:", exc)
        return fallback


def write_text(prompt: str, fallback: str) -> str:
    """Plain-English completion; falls back on any error."""
    if not is_configured():
        return fallback
    try:
        return str(chat(prompt + "\nReply in plain English sentences. No JSON, no code.")).strip() or fallback
    except Exception as exc:  # noqa: BLE001
        print("  LLM failed:", exc)
        return fallback


def write_code(prompt: str, fallback: str, run: Callable[[str], Any]) -> Any:
    """Generate a ```python`` block, execute it, and on failure send the
    traceback back to the model (up to 3 attempts). Returns (result, code)."""
    error = ""
    attempts = 3 if is_configured() else 0
    for attempt in range(attempts):
        try:
            hint = f"\nYour previous code failed:\n{error}\nFix it." if error else ""
            text = chat(prompt + hint + "\nReply with one ```python block.")
            code = re.search(r"```(?:python)?\s*(.*?)```", text, re.S).group(1)
            return run(code), code
        except Exception as exc:  # noqa: BLE001
            error = str(exc)[-700:]
            print(f"  attempt {attempt + 1} failed: {error[-200:]}")
    return run(fallback), fallback
