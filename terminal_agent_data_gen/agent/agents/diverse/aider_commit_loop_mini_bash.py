from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("aider_commit_loop_mini_bash", __file__)
default = AGENT
