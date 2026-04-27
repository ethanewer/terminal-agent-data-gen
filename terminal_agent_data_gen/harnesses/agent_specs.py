from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from terminal_agent_data_gen.config import AgentConfig

from .tools import Bash, Edit, Find, Grep, Ls, Read, Tool, Write, default_tools, tool_from_config, tool_from_dict, tool_to_dict


DEFAULT_AGENT_COMPAT_VERSION = "0.70.2"
DEFAULT_ALLOWED_TOOLS = ["read", "bash", "edit", "write"]


@dataclass
class Agent:
    """Model-facing definition for a local terminal agent."""

    name: str = "default-terminal-agent"
    version: str = DEFAULT_AGENT_COMPAT_VERSION
    system_prompt: str | None = None
    append_system_prompt: list[str] = field(default_factory=list)
    tools: list[Tool] = field(default_factory=default_tools)


AgentDefinition = Agent


def agent_definition_from_config(config: AgentConfig) -> Agent:
    tool_ids = list(config.allowed_tools) if config.allowed_tools is not None else DEFAULT_ALLOWED_TOOLS.copy()
    tools = [tool for tool_id in tool_ids if (tool := tool_from_config(tool_id, config)) is not None]
    return Agent(
        name=config.name,
        version=config.version,
        system_prompt=config.system_prompt,
        append_system_prompt=list(config.append_system_prompt),
        tools=tools,
    )


def agent_definition_from_dict(data: dict[str, Any]) -> Agent:
    raw_tools = data.get("tools")
    return Agent(
        name=data.get("name", "default-terminal-agent"),
        version=data.get("version", DEFAULT_AGENT_COMPAT_VERSION),
        system_prompt=data.get("system_prompt"),
        append_system_prompt=list(data.get("append_system_prompt") or []),
        tools=[tool for value in raw_tools if (tool := tool_from_dict(value)) is not None] if raw_tools is not None else default_tools(),
    )


def agent_definition_to_dict(definition: Agent) -> dict[str, Any]:
    return {
        "name": definition.name,
        "version": definition.version,
        "system_prompt": definition.system_prompt,
        "append_system_prompt": list(definition.append_system_prompt),
        "tools": [tool_to_dict(tool) for tool in definition.tools],
    }


def effective_tool_names(definition: Agent) -> list[str]:
    return [tool.resolved_name for tool in definition.tools]


__all__ = [
    "Agent",
    "AgentDefinition",
    "Bash",
    "Edit",
    "Find",
    "Grep",
    "Ls",
    "Read",
    "Tool",
    "Write",
    "agent_definition_from_config",
    "agent_definition_from_dict",
    "agent_definition_to_dict",
    "effective_tool_names",
]
