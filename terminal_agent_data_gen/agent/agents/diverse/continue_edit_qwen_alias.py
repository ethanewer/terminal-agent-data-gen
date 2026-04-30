from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("continue_edit_qwen_alias", __file__)
default = AGENT
