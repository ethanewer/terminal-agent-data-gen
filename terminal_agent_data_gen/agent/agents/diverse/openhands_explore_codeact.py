from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("openhands_explore_codeact", __file__)
default = AGENT
