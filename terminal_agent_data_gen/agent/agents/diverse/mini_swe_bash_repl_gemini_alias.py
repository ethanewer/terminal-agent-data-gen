from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("mini_swe_bash_repl_gemini_alias", __file__)
default = AGENT
