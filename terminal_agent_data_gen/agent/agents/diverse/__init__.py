"""Diverse local agent definitions.

Every module in this package is path-loadable with config ``agent.path``.
Most variants are prompt/tool-surface definitions for the shared local
function-calling runtime. ``terminus_2.py`` exports a custom tmux-style harness.
"""

from __future__ import annotations

from .surfaces import VARIANT_NAMES, make_agent

__all__ = ["VARIANT_NAMES", "make_agent"]
