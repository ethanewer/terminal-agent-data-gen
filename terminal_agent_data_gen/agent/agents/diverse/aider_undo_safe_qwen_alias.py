from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("aider_undo_safe_qwen_alias", __file__)
default = AGENT
