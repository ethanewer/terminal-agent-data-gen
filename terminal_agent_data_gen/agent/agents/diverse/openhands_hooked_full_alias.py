from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("openhands_hooked_full_alias", __file__)
default = AGENT
