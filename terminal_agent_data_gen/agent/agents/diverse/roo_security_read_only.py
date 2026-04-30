from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("roo_security_read_only", __file__)
default = AGENT
