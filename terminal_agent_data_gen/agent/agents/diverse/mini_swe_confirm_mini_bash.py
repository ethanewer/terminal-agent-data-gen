from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("mini_swe_confirm_mini_bash", __file__)
default = AGENT
