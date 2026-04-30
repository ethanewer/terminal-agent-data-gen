from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("goose_desktop_cli_gemini_alias", __file__)
default = AGENT
