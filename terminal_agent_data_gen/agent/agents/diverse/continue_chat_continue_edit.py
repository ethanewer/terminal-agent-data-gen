from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("continue_chat_continue_edit", __file__)
default = AGENT
