from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("aider_lint_test_codeact", __file__)
default = AGENT
