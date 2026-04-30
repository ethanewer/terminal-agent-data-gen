from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("openhands_codeact_continue_edit", __file__)
default = AGENT
