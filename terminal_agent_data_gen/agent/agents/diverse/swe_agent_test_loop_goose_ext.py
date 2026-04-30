from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("swe_agent_test_loop_goose_ext", __file__)
default = AGENT
