from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("swe_agent_submit_patch_full_alias", __file__)
default = AGENT
