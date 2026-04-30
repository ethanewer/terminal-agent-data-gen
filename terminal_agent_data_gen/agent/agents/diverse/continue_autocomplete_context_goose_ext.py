from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("continue_autocomplete_context_goose_ext", __file__)
default = AGENT
