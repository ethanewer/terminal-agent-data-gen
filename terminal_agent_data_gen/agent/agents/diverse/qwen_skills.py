from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("qwen_skills", __file__)
default = AGENT
