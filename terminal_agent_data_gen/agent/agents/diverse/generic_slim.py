from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("generic_slim", __file__)
default = AGENT
