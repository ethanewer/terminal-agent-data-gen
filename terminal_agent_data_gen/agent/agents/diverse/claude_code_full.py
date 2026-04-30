from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("claude_code_full", __file__)
default = AGENT
