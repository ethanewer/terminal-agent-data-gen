from __future__ import annotations

from pathlib import Path
from typing import Any, Type

from terminal_agent_data_gen.config import AgentConfig

from .base import Tool, ToolDefinition
from .bash import Bash, create_bash_tool
from .edit import Edit, create_edit_tool
from .find import Find, create_find_tool
from .grep import Grep, create_grep_tool
from .ls import Ls, create_ls_tool
from .read import Read, create_read_tool
from .write import Write, create_write_tool


BUILTIN_TOOL_CLASSES: dict[str, Type[Tool]] = {
    "read": Read,
    "bash": Bash,
    "edit": Edit,
    "write": Write,
    "grep": Grep,
    "find": Find,
    "ls": Ls,
}


def default_tools() -> list[Tool]:
    return [Read(), Bash(), Edit(), Write()]


def create_all_tools(cwd: Path) -> dict[str, ToolDefinition]:
    return {
        "read": create_read_tool(cwd),
        "bash": create_bash_tool(cwd),
        "edit": create_edit_tool(cwd),
        "write": create_write_tool(cwd),
        "grep": create_grep_tool(cwd),
        "find": create_find_tool(cwd),
        "ls": create_ls_tool(cwd),
    }


def build_tool_definitions(cwd: Path, tools: list[Tool]) -> list[ToolDefinition]:
    return [tool.build(cwd) for tool in tools]


def tool_from_config(tool_id: str, config: AgentConfig) -> Tool | None:
    tool_class = BUILTIN_TOOL_CLASSES.get(tool_id)
    if tool_class is None:
        return None
    return tool_from_overrides(
        tool_id,
        tool_name=config.tool_names.get(tool_id),
        tool_description=config.tool_descriptions.get(tool_id),
        parameter_descriptions=config.tool_parameter_descriptions.get(tool_id, {}),
    )


def tool_from_overrides(
    tool_id: str,
    *,
    tool_name: str | None = None,
    tool_description: str | None = None,
    parameter_descriptions: dict[str, str] | None = None,
) -> Tool | None:
    tool_class = BUILTIN_TOOL_CLASSES.get(tool_id)
    if tool_class is None:
        return None
    parameter_descriptions = dict(parameter_descriptions or {})
    kwargs: dict[str, Any] = {
        "tool_name": tool_name,
        "tool_description": tool_description,
    }
    extra_parameter_descriptions = {}
    for parameter_path, description in parameter_descriptions.items():
        field_name = tool_class.parameter_description_fields.get(parameter_path)
        if field_name is None:
            extra_parameter_descriptions[parameter_path] = description
        else:
            kwargs[field_name] = description
    if extra_parameter_descriptions:
        kwargs["extra_parameter_descriptions"] = extra_parameter_descriptions
    return tool_class(**kwargs)


def tool_to_dict(tool: Tool) -> dict[str, Any]:
    return {
        "type": tool.default_name,
        "tool_name": tool.tool_name,
        "tool_description": tool.tool_description,
        "parameter_descriptions": tool.parameter_descriptions(),
    }


def tool_from_dict(data: dict[str, Any]) -> Tool | None:
    return tool_from_overrides(
        str(data["type"]),
        tool_name=data.get("tool_name"),
        tool_description=data.get("tool_description"),
        parameter_descriptions=data.get("parameter_descriptions") or {},
    )
