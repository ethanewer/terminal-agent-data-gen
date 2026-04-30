from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("cline_browserless_codeact", __file__)
default = AGENT
