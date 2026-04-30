from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("mini_swe_compact_goose_ext", __file__)
default = AGENT
