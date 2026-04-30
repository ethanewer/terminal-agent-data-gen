from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("openai_shell", __file__)
default = AGENT
