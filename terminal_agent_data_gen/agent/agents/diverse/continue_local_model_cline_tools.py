from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("continue_local_model_cline_tools", __file__)
default = AGENT
