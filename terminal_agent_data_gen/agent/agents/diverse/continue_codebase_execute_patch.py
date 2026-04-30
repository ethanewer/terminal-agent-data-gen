from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("continue_codebase_execute_patch", __file__)
default = AGENT
