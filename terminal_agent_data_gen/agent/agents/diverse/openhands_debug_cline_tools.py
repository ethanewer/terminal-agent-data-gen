from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("openhands_debug_cline_tools", __file__)
default = AGENT
