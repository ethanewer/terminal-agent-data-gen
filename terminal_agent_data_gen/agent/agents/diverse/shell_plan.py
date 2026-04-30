from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("shell_plan", __file__)
default = AGENT
