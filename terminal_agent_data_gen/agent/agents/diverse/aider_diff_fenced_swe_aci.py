from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("aider_diff_fenced_swe_aci", __file__)
default = AGENT
