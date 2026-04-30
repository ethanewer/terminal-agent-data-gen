from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("hybrid_codex_gemini", __file__)
default = AGENT
