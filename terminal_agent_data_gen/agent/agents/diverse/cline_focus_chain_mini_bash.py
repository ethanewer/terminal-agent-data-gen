from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("cline_focus_chain_mini_bash", __file__)
default = AGENT
