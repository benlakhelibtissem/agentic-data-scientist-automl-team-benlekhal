"""Central configuration for the reproduction project.

Reads ``configs/default.yaml`` (hyper-parameters, seeds, model IDs) once at
startup and exposes a few process-wide settings. Environment variables
(``GROQ_API_KEY``, ``PORT``, ``AQ_MODEL``) override the YAML at runtime.
"""
from __future__ import annotations

import os
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load() -> dict:
    path = os.path.join(ROOT, "configs", "default.yaml")
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


CFG: dict = _load()

HOST: str = str(CFG.get("server", {}).get("host", "127.0.0.1"))
PORT: int = int(os.environ.get("PORT", CFG.get("server", {}).get("port", 5000)))
MAX_UPLOAD_MB: int = int(CFG.get("server", {}).get("max_upload_mb", 5))

# Groq / Qwen settings (the frontend settings widget can change these at runtime)
DEFAULT_MODEL: str = str(CFG.get("llm", {}).get("model", "qwen/qwen3.8-27b"))
API_KEY_ENV: str = str(CFG.get("llm", {}).get("api_key_env", "GROQ_API_KEY"))
LLM_TEMPERATURE: float = float(CFG.get("llm", {}).get("temperature", 0.0))
LLM_MAX_TOKENS: int = int(CFG.get("llm", {}).get("max_tokens", 900))
