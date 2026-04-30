from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("roo_autonomous_aider_diff", __file__)
default = AGENT
