from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("swe_agent_search_open_edit_cline_tools", __file__)
default = AGENT
