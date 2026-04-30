from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("openhands_quality_gate_mini_bash", __file__)
default = AGENT
