from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("cline_new_task_qwen_alias", __file__)
default = AGENT
