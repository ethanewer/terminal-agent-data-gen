from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("cline_codebase_read_only", __file__)
default = AGENT
