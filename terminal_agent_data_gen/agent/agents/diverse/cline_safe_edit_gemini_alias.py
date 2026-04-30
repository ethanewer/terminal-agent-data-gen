from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("cline_safe_edit_gemini_alias", __file__)
default = AGENT
