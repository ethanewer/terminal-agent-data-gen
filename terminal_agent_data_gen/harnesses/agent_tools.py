from __future__ import annotations

from pathlib import Path

from .agent_specs import AgentDefinition
from .tools import (
    Bash,
    Edit,
    Find,
    Grep,
    Ls,
    Read,
    Tool,
    ToolDefinition,
    Write,
    create_all_tools,
    create_error_tool_result,
    default_agent_max_tokens,
    escape_xml,
    map_deepseek_reasoning_effort,
    now_ms,
    parse_timestamp_ms,
    repair_json,
    sanitize_surrogates,
    terminate_process_group,
    validate_tool_arguments,
)
from .tools import build_tool_definitions as _build_tool_definitions


def build_tool_definitions(cwd: Path, definition: AgentDefinition) -> list[ToolDefinition]:
    return _build_tool_definitions(cwd, definition.tools)


__all__ = [
    "Bash",
    "Edit",
    "Find",
    "Grep",
    "Ls",
    "Read",
    "Tool",
    "ToolDefinition",
    "Write",
    "build_tool_definitions",
    "create_all_tools",
    "create_error_tool_result",
    "default_agent_max_tokens",
    "escape_xml",
    "map_deepseek_reasoning_effort",
    "now_ms",
    "parse_timestamp_ms",
    "repair_json",
    "sanitize_surrogates",
    "terminate_process_group",
    "validate_tool_arguments",
]
