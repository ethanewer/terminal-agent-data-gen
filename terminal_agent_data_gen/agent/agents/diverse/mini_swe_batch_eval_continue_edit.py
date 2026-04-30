from __future__ import annotations

from .surfaces import make_agent

AGENT = make_agent("mini_swe_batch_eval_continue_edit", __file__)
default = AGENT
