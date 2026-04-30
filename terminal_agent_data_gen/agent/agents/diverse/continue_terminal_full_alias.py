from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("continue_terminal_full_alias", __file__)
default = AGENT
