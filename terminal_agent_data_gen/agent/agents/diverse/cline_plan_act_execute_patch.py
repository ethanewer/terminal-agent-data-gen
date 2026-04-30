from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("cline_plan_act_execute_patch", __file__)
default = AGENT
