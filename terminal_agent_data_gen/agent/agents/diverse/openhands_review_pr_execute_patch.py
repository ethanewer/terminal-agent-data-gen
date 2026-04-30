from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("openhands_review_pr_execute_patch", __file__)
default = AGENT
