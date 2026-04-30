from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("hybrid_qwen_opencode", __file__)
default = AGENT
