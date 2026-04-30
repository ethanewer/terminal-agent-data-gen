from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("mini_swe_linear_history_shell_edit", __file__)
default = AGENT
