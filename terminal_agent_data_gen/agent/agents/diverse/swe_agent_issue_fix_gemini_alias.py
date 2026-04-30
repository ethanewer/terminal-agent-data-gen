from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("swe_agent_issue_fix_gemini_alias", __file__)
default = AGENT
