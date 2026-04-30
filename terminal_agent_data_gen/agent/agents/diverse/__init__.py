"""Diverse local function-calling agent definitions.

The generated variant modules in this package are path-loadable with config
``agent.path``. Support modules such as ``surfaces.py`` and ``__init__.py`` are
not standalone agents. The Terminus-2 tmux harness lives in the sibling
``terminal_agent_data_gen.agent.agents.terminus_2`` package.
"""

from __future__ import annotations

from .surfaces import VARIANT_NAMES, make_agent

__all__ = ["VARIANT_NAMES", "make_agent"]
