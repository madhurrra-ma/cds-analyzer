"""Settings for the explanation feature, read from environment variables or a .env file.

Two providers are supported:
  gemini     Google Gemini   key in GEMINI_API_KEY (or GOOGLE_API_KEY)   default model gemini-flash-latest
  anthropic  Anthropic Claude key in ANTHROPIC_API_KEY                   default model claude-fable-5-2

CDS_LLM_PROVIDER chooses explicitly. If it is not set, Gemini is used when a Gemini key exists, otherwise Claude.
The key is read on the server side only and is never written to the page, logs or reports.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

PROVIDERS = {
    "gemini": {"name": "Google Gemini", "keys": ["GEMINI_API_KEY", "GOOGLE_API_KEY"], "model": "gemini-flash-latest",
               "console": "aistudio.google.com (Get API key)", "package": "google-genai", "max_tokens": 8000},
    "anthropic": {"name": "Anthropic Claude", "keys": ["ANTHROPIC_API_KEY"], "model": "claude-fable-5-2",
                  "console": "console.anthropic.com (Settings → API keys)", "package": "anthropic", "max_tokens": 2500},
}
DEFAULT_PROVIDER = "gemini"
# Kept for code that refers to a single key name: the key of the active provider.
KEY_NAME = PROVIDERS[DEFAULT_PROVIDER]["keys"][0]


def _read_text(path: Path) -> str:
    """Read .env whatever Notepad saved it as (UTF-8, UTF-8 with BOM, or UTF-16)."""
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    return raw.decode("utf-8-sig", errors="replace")


def env_file_status(path: Path | None = None) -> dict:
    """What the app can see about .env, without revealing any value (shown on the page when no key is found)."""
    path = path or ROOT / ".env"
    near = sorted(p.name for p in ROOT.glob(".env*")) + sorted(p.name for p in ROOT.glob("env*"))
    st = {"path": str(path), "exists": path.exists(), "files_nearby": near, "names": [], "placeholder": []}
    if path.exists():
        for line in _read_text(path).splitlines():
            line = line.strip()
            if line.lower().startswith("export "):
                line = line[7:].strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = (x.strip().strip('"').strip("'") for x in line.split("=", 1))
            st["names"].append(k)
            if not v or v.startswith("your-"):
                st["placeholder"].append(k)
    return st


def load_env_file(path: Path | None = None) -> None:
    """Minimal .env reader: KEY=value lines; existing (non-empty) environment variables win."""
    path = path or ROOT / ".env"
    if not path.exists():
        return
    for line in _read_text(path).splitlines():
        line = line.strip()
        if line.lower().startswith("export "):
            line = line[7:].strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and value and not os.environ.get(key, "").strip():
            os.environ[key] = value


def _key(provider: str) -> tuple[str, str]:
    for name in PROVIDERS[provider]["keys"]:
        v = os.environ.get(name, "").strip()
        if v and not v.startswith("your-"):
            return name, v
    return PROVIDERS[provider]["keys"][0], ""


def settings() -> dict:
    load_env_file()
    provider = os.environ.get("CDS_LLM_PROVIDER", "").strip().lower()
    if provider not in PROVIDERS:
        provider = "gemini" if _key("gemini")[1] else ("anthropic" if _key("anthropic")[1] else DEFAULT_PROVIDER)
    p = PROVIDERS[provider]
    key_name, key = _key(provider)
    try:
        max_tokens = int(os.environ.get("CDS_LLM_MAX_TOKENS", str(p["max_tokens"])))
    except ValueError:
        max_tokens = p["max_tokens"]
    return {
        "provider": provider, "provider_name": p["name"], "key_name": key_name, "console": p["console"], "package": p["package"],
        "configured": bool(key),
        "api_key": key,
        "model": os.environ.get("CDS_LLM_MODEL", "").strip() or p["model"],
        "max_tokens": max(500, min(max_tokens, 16000)),
    }


def masked_key() -> str:
    key = settings()["api_key"]
    return f"{key[:7]}…{key[-4:]}" if len(key) > 14 else ("set" if key else "not set")
