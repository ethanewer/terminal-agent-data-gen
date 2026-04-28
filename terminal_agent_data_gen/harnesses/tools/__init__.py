from __future__ import annotations

from pathlib import Path

from .base import (
    Tool,
    ToolDefinition,
    create_error_tool_result,
    default_agent_max_tokens,
    escape_xml,
    map_deepseek_reasoning_effort,
    now_ms,
    parse_timestamp_ms,
    repair_json,
    sanitize_surrogates,
    terminate_process_group,
    tool_from_dict,
    tool_to_dict,
    validate_tool_arguments,
)
from .bash import create_bash_tool
from .edit import create_edit_tool
from .find import create_find_tool
from .grep import create_grep_tool
from .ls import create_ls_tool
from .read import create_read_tool
from .write import create_write_tool


def Read(
    *,
    tool_description: str,
    path_description: str,
    offset_description: str,
    limit_description: str,
    tool_name: str = "read",
    prompt_snippet: str | None = None,
    prompt_guidelines: list[str] | None = None,
) -> Tool:
    return Tool(
        kind="read",
        name=tool_name,
        description=tool_description,
        prompt_snippet=prompt_snippet,
        prompt_guidelines=list(prompt_guidelines or []),
        parameters={
            "type": "object",
            "required": ["path"],
            "properties": {
                "path": {"type": "string", "description": path_description},
                "offset": {"type": "number", "description": offset_description},
                "limit": {"type": "number", "description": limit_description},
            },
        },
    )


def Bash(
    *,
    tool_description: str,
    command_description: str,
    timeout_description: str,
    tool_name: str = "bash",
    prompt_snippet: str | None = None,
    prompt_guidelines: list[str] | None = None,
) -> Tool:
    return Tool(
        kind="bash",
        name=tool_name,
        description=tool_description,
        prompt_snippet=prompt_snippet,
        prompt_guidelines=list(prompt_guidelines or []),
        parameters={
            "type": "object",
            "required": ["command"],
            "properties": {
                "command": {"type": "string", "description": command_description},
                "timeout": {"type": "number", "description": timeout_description},
            },
        },
    )


def Edit(
    *,
    tool_description: str,
    path_description: str,
    edits_description: str,
    old_text_description: str,
    new_text_description: str,
    tool_name: str = "edit",
    prompt_snippet: str | None = None,
    prompt_guidelines: list[str] | None = None,
) -> Tool:
    return Tool(
        kind="edit",
        name=tool_name,
        description=tool_description,
        prompt_snippet=prompt_snippet,
        prompt_guidelines=list(prompt_guidelines or []),
        parameters={
            "type": "object",
            "required": ["path", "edits"],
            "properties": {
                "path": {"type": "string", "description": path_description},
                "edits": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["oldText", "newText"],
                        "properties": {
                            "oldText": {"type": "string", "description": old_text_description},
                            "newText": {"type": "string", "description": new_text_description},
                        },
                        "additionalProperties": False,
                    },
                    "description": edits_description,
                },
            },
            "additionalProperties": False,
        },
    )


def Write(
    *,
    tool_description: str,
    path_description: str,
    content_description: str,
    tool_name: str = "write",
    prompt_snippet: str | None = None,
    prompt_guidelines: list[str] | None = None,
) -> Tool:
    return Tool(
        kind="write",
        name=tool_name,
        description=tool_description,
        prompt_snippet=prompt_snippet,
        prompt_guidelines=list(prompt_guidelines or []),
        parameters={
            "type": "object",
            "required": ["path", "content"],
            "properties": {
                "path": {"type": "string", "description": path_description},
                "content": {"type": "string", "description": content_description},
            },
        },
    )


def Grep(
    *,
    tool_description: str,
    pattern_description: str,
    path_description: str,
    glob_description: str,
    ignore_case_description: str,
    literal_description: str,
    context_description: str,
    limit_description: str,
    tool_name: str = "grep",
    prompt_snippet: str | None = None,
    prompt_guidelines: list[str] | None = None,
) -> Tool:
    return Tool(
        kind="grep",
        name=tool_name,
        description=tool_description,
        prompt_snippet=prompt_snippet,
        prompt_guidelines=list(prompt_guidelines or []),
        parameters={
            "type": "object",
            "required": ["pattern"],
            "properties": {
                "pattern": {"type": "string", "description": pattern_description},
                "path": {"type": "string", "description": path_description},
                "glob": {"type": "string", "description": glob_description},
                "ignoreCase": {"type": "boolean", "description": ignore_case_description},
                "literal": {"type": "boolean", "description": literal_description},
                "context": {"type": "number", "description": context_description},
                "limit": {"type": "number", "description": limit_description},
            },
        },
    )


def Find(
    *,
    tool_description: str,
    pattern_description: str,
    path_description: str,
    limit_description: str,
    tool_name: str = "find",
    prompt_snippet: str | None = None,
    prompt_guidelines: list[str] | None = None,
) -> Tool:
    return Tool(
        kind="find",
        name=tool_name,
        description=tool_description,
        prompt_snippet=prompt_snippet,
        prompt_guidelines=list(prompt_guidelines or []),
        parameters={
            "type": "object",
            "required": ["pattern"],
            "properties": {
                "pattern": {"type": "string", "description": pattern_description},
                "path": {"type": "string", "description": path_description},
                "limit": {"type": "number", "description": limit_description},
            },
        },
    )


def Ls(
    *,
    tool_description: str,
    path_description: str,
    limit_description: str,
    tool_name: str = "ls",
    prompt_snippet: str | None = None,
    prompt_guidelines: list[str] | None = None,
) -> Tool:
    return Tool(
        kind="ls",
        name=tool_name,
        description=tool_description,
        prompt_snippet=prompt_snippet,
        prompt_guidelines=list(prompt_guidelines or []),
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": path_description},
                "limit": {"type": "number", "description": limit_description},
            },
        },
    )


TOOL_IMPLEMENTATIONS = {
    "read": create_read_tool,
    "bash": create_bash_tool,
    "edit": create_edit_tool,
    "write": create_write_tool,
    "grep": create_grep_tool,
    "find": create_find_tool,
    "ls": create_ls_tool,
}


def build_tool_definitions(cwd: Path, tools: list[Tool]) -> list[ToolDefinition]:
    definitions = []
    for tool in tools:
        create_tool = TOOL_IMPLEMENTATIONS.get(tool.kind)
        if create_tool is not None:
            definitions.append(create_tool(cwd, tool))
    return definitions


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
    "create_error_tool_result",
    "default_agent_max_tokens",
    "escape_xml",
    "map_deepseek_reasoning_effort",
    "now_ms",
    "parse_timestamp_ms",
    "repair_json",
    "sanitize_surrogates",
    "terminate_process_group",
    "tool_from_dict",
    "tool_to_dict",
    "validate_tool_arguments",
]
