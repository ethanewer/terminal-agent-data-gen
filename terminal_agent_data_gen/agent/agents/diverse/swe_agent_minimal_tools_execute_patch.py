from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("swe_agent_minimal_tools_execute_patch", __file__)
default = AGENT
