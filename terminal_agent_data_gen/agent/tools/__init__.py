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
from .patch import create_apply_patch_tool, create_replace_tool, create_shell_dir_tool
from .read import create_read_tool
from .todo import create_update_plan_tool
from .write import create_write_tool


def Read(
    *,
    tool_description: str,
    path_description: str,
    offset_description: str,
    limit_description: str,
    tool_name: str = "read",
) -> Tool:
    return Tool(
        kind="read",
        name=tool_name,
        description=tool_description,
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
) -> Tool:
    return Tool(
        kind="bash",
        name=tool_name,
        description=tool_description,
        parameters={
            "type": "object",
            "required": ["command"],
            "properties": {
                "command": {"type": "string", "description": command_description},
                "timeout": {"type": "number", "description": timeout_description},
            },
        },
    )


def ShellDir(
    *,
    tool_description: str,
    command_description: str,
    description_description: str,
    directory_description: str,
    timeout_description: str,
    tool_name: str = "run_shell_command",
) -> Tool:
    return Tool(
        kind="shell_dir",
        name=tool_name,
        description=tool_description,
        parameters={
            "type": "object",
            "required": ["command"],
            "properties": {
                "command": {"type": "string", "description": command_description},
                "description": {"type": "string", "description": description_description},
                "directory": {"type": "string", "description": directory_description},
                "timeout": {"type": "number", "description": timeout_description},
            },
            "additionalProperties": False,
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
) -> Tool:
    return Tool(
        kind="edit",
        name=tool_name,
        description=tool_description,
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


def Replace(
    *,
    tool_description: str,
    file_path_description: str,
    old_string_description: str,
    new_string_description: str,
    expected_replacements_description: str,
    tool_name: str = "replace",
) -> Tool:
    return Tool(
        kind="replace",
        name=tool_name,
        description=tool_description,
        parameters={
            "type": "object",
            "required": ["file_path", "old_string", "new_string"],
            "properties": {
                "file_path": {"type": "string", "description": file_path_description},
                "old_string": {"type": "string", "description": old_string_description},
                "new_string": {"type": "string", "description": new_string_description},
                "expected_replacements": {"type": "number", "description": expected_replacements_description},
            },
            "additionalProperties": False,
        },
    )


def ApplyPatch(
    *,
    tool_description: str,
    patch_description: str,
    tool_name: str = "apply_patch",
) -> Tool:
    return Tool(
        kind="apply_patch",
        name=tool_name,
        description=tool_description,
        parameters={
            "type": "object",
            "required": ["patch"],
            "properties": {
                "patch": {"type": "string", "description": patch_description},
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
) -> Tool:
    return Tool(
        kind="write",
        name=tool_name,
        description=tool_description,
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
) -> Tool:
    return Tool(
        kind="grep",
        name=tool_name,
        description=tool_description,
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
) -> Tool:
    return Tool(
        kind="find",
        name=tool_name,
        description=tool_description,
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
) -> Tool:
    return Tool(
        kind="ls",
        name=tool_name,
        description=tool_description,
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": path_description},
                "limit": {"type": "number", "description": limit_description},
            },
        },
    )


def UpdatePlan(
    *,
    tool_description: str,
    explanation_description: str,
    plan_description: str,
    step_description: str,
    status_description: str,
    tool_name: str = "update_plan",
) -> Tool:
    return Tool(
        kind="update_plan",
        name=tool_name,
        description=tool_description,
        parameters={
            "type": "object",
            "required": ["plan"],
            "properties": {
                "explanation": {"type": "string", "description": explanation_description},
                "plan": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["step", "status"],
                        "properties": {
                            "step": {"type": "string", "description": step_description},
                            "status": {
                                "type": "string",
                                "enum": ["pending", "in_progress", "completed"],
                                "description": status_description,
                            },
                        },
                        "additionalProperties": False,
                    },
                    "description": plan_description,
                },
            },
            "additionalProperties": False,
        },
    )


TOOL_IMPLEMENTATIONS = {
    "read": create_read_tool,
    "bash": create_bash_tool,
    "shell_dir": create_shell_dir_tool,
    "edit": create_edit_tool,
    "replace": create_replace_tool,
    "apply_patch": create_apply_patch_tool,
    "write": create_write_tool,
    "grep": create_grep_tool,
    "find": create_find_tool,
    "ls": create_ls_tool,
    "update_plan": create_update_plan_tool,
}


def build_tool_definitions(cwd: Path, tools: list[Tool]) -> list[ToolDefinition]:
    definitions = []
    for tool in tools:
        create_tool = TOOL_IMPLEMENTATIONS.get(tool.kind)
        if create_tool is not None:
            definitions.append(create_tool(cwd, tool))
    return definitions


__all__ = [
    "ApplyPatch",
    "Bash",
    "Edit",
    "Find",
    "Grep",
    "Ls",
    "Read",
    "Replace",
    "ShellDir",
    "Tool",
    "ToolDefinition",
    "UpdatePlan",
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
