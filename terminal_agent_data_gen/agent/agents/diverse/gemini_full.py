from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("gemini_full", __file__)
default = AGENT
