from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("aider_file_set_gemini_alias", __file__)
default = AGENT
