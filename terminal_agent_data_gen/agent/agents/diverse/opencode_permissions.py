from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("opencode_permissions", __file__)
default = AGENT
