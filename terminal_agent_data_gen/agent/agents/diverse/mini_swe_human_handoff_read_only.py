from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("mini_swe_human_handoff_read_only", __file__)
default = AGENT
