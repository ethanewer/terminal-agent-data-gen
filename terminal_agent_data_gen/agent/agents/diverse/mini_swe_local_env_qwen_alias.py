from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("mini_swe_local_env_qwen_alias", __file__)
default = AGENT
