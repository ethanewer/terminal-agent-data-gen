from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("search_edit", __file__)
default = AGENT
