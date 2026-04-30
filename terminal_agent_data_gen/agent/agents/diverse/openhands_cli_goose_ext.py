from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("openhands_cli_goose_ext", __file__)
default = AGENT
