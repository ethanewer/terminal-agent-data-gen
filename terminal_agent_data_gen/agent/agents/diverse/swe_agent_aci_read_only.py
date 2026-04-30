from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("swe_agent_aci_read_only", __file__)
default = AGENT
