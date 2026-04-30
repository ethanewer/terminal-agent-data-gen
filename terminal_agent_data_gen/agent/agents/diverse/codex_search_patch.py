from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("codex_search_patch", __file__)
default = AGENT
