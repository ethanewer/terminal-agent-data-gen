from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("roo_qa_execute_patch", __file__)
default = AGENT
