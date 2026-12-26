"""ClauseInsight — Per-request API key override
===============================================

A visitor can enter their own OpenAI API key in the browser ("Use your own
OpenAI API key" on the home page). The browser sends it with each API call
in the ``X-OpenAI-Key`` header. The server keeps it in a context variable
for the lifetime of that request only, so:

  - nothing is written to disk, to logs, or to the shared ``.env``;
  - other visitors and the server's default key are not changed;
  - when no key is sent, the ``OPENAI_API_KEY`` from ``.env`` is used.

Every OpenAI client in the project asks ``active_api_key()`` for its key,
so models, prompts and retrieval behaviour are the same with any key.
"""

from __future__ import annotations

import contextvars
import os

_override: contextvars.ContextVar[str] = contextvars.ContextVar(
    "ci_openai_key_override", default=""
)


def clean_key(value: object) -> str:
    """Validate a visitor-supplied key. Empty means "use the server default"."""
    key = str(value or "").strip()
    if not key:
        return ""
    if len(key) > 200 or any(ch.isspace() for ch in key):
        raise ValueError("That OpenAI API key is not valid.")
    return key


def set_override(key: object):
    """Use ``key`` for OpenAI calls on this request thread. Returns a token."""
    return _override.set(clean_key(key))


def reset_override(token) -> None:
    """End the override for this request thread (works for empty keys too)."""
    _override.reset(token)


def current_override() -> str:
    """The visitor's key for this request, or "" when the default is in use."""
    return _override.get()


def active_api_key() -> str:
    """The key an OpenAI client should use right now."""
    return _override.get() or os.environ.get("OPENAI_API_KEY", "")
