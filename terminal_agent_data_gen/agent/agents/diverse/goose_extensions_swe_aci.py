from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("goose_extensions_swe_aci", __file__)
default = AGENT
