from __future__ import annotations

import argparse
import copy
import concurrent.futures
import json
import math
import os
import signal
import subprocess
import sys
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

from terminal_agent_data_gen.config import AppConfig
from terminal_agent_data_gen.dataset import TaskSpec
from terminal_agent_data_gen.util import monotonic_ms, utc_now, write_json

from .base import HarnessResult
from .tools import (
    Tool,
    ToolDefinition,
    build_tool_definitions as build_tool_definitions_for_specs,
    create_error_tool_result,
    default_agent_max_tokens,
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


@dataclass
class Agent:
    name: str = "default-terminal-agent"
    version: str = "0.70.2"
    system_prompt: str | None = None
    append_system_prompt: list[str] = field(default_factory=list)
    tools: list[Tool] = field(default_factory=list)


def agent_to_dict(agent: Agent) -> dict[str, Any]:
    return {
        "name": agent.name,
        "version": agent.version,
        "system_prompt": agent.system_prompt,
        "append_system_prompt": list(agent.append_system_prompt),
        "tools": [tool_to_dict(tool) for tool in agent.tools],
    }


def agent_from_dict(data: dict[str, Any]) -> Agent:
    return Agent(
        name=data.get("name", "default-terminal-agent"),
        version=data.get("version", "0.70.2"),
        system_prompt=data.get("system_prompt"),
        append_system_prompt=list(data.get("append_system_prompt") or []),
        tools=[tool_from_dict(value) for value in data.get("tools", [])],
    )


def agent_from_config(config: Any, base_agent: Agent | None = None) -> Agent:
    if base_agent is None:
        from .default import agent as base_agent
    result = clone_agent(base_agent)
    result.name = config.name
    result.version = config.version
    result.system_prompt = config.system_prompt or base_agent.system_prompt
    result.append_system_prompt = list(config.append_system_prompt)
    if config.allowed_tools is not None:
        allowed = set(config.allowed_tools)
        result.tools = [tool for tool in result.tools if tool.kind in allowed or tool.name in allowed]
    for tool in result.tools:
        if tool.kind in config.tool_names:
            tool.name = config.tool_names[tool.kind]
        if tool.kind in config.tool_descriptions:
            tool.description = config.tool_descriptions[tool.kind]
        for path, description in config.tool_parameter_descriptions.get(tool.kind, {}).items():
            set_parameter_description(tool.parameters, path, description)
    return result


def clone_agent(agent: Agent) -> Agent:
    return Agent(
        name=agent.name,
        version=agent.version,
        system_prompt=agent.system_prompt,
        append_system_prompt=list(agent.append_system_prompt),
        tools=[
            Tool(
                kind=tool.kind,
                name=tool.name,
                description=tool.description,
                parameters=copy.deepcopy(tool.parameters),
                prompt_snippet=tool.prompt_snippet,
                prompt_guidelines=list(tool.prompt_guidelines),
            )
            for tool in agent.tools
        ],
    )


def set_parameter_description(schema: dict, parameter_path: str, description: str) -> None:
    parts = [part.removesuffix("[]") for part in parameter_path.split(".") if part]
    node = schema
    for part in parts:
        if node.get("type") == "array" and isinstance(node.get("items"), dict):
            node = node["items"]
        properties = node.get("properties") if isinstance(node, dict) else None
        if not isinstance(properties, dict) or part not in properties:
            return
        node = properties[part]
    if isinstance(node, dict):
        node["description"] = description


def default_system_prompt() -> str:
    from .default import SYSTEM_PROMPT

    return SYSTEM_PROMPT


EMPTY_USAGE = {
    "input": 0,
    "output": 0,
    "cacheRead": 0,
    "cacheWrite": 0,
    "totalTokens": 0,
    "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": 0},
}

COMPACTION_SUMMARY_PREFIX = """The conversation history before this point was compacted into the following summary:

<summary>
"""
COMPACTION_SUMMARY_SUFFIX = """
</summary>"""

SUMMARIZATION_SYSTEM_PROMPT = """You are a context summarization assistant. Your task is to read a conversation between a user and an AI coding assistant, then produce a structured summary following the exact format specified.

Do NOT continue the conversation. Do NOT respond to any questions in the conversation. ONLY output the structured summary."""

SUMMARIZATION_PROMPT = """The messages above are a conversation to summarize. Create a structured context checkpoint summary that another LLM will use to continue the work.

Use this EXACT format:

## Goal
[What is the user trying to accomplish? Can be multiple items if the session covers different tasks.]

## Constraints & Preferences
- [Any constraints, preferences, or requirements mentioned by user]
- [Or "(none)" if none were mentioned]

## Progress
### Done
- [x] [Completed tasks/changes]

### In Progress
- [ ] [Current work]

### Blocked
- [Issues preventing progress, if any]

## Key Decisions
- **[Decision]**: [Brief rationale]

## Next Steps
1. [Ordered list of what should happen next]

## Critical Context
- [Any data, examples, or references needed to continue]
- [Or "(none)" if not applicable]

Keep each section concise. Preserve exact file paths, function names, and error messages."""

UPDATE_SUMMARIZATION_PROMPT = """The messages above are NEW conversation messages to incorporate into the existing summary provided in <previous-summary> tags.

Update the existing structured summary with new information. RULES:
- PRESERVE all existing information from the previous summary
- ADD new progress, decisions, and context from the new messages
- UPDATE the Progress section: move items from "In Progress" to "Done" when completed
- UPDATE "Next Steps" based on what was accomplished
- PRESERVE exact file paths, function names, and error messages
- If something is no longer relevant, you may remove it

Use this EXACT format:

## Goal
[Preserve existing goals, add new ones if the task expanded]

## Constraints & Preferences
- [Preserve existing, add new ones discovered]

## Progress
### Done
- [x] [Include previously done items AND newly completed items]

### In Progress
- [ ] [Current work - update based on progress]

### Blocked
- [Current blockers - remove if resolved]

## Key Decisions
- **[Decision]**: [Brief rationale] (preserve all previous, add new)

## Next Steps
1. [Update based on current state]

## Critical Context
- [Preserve important context, add new if needed]

Keep each section concise. Preserve exact file paths, function names, and error messages."""

TURN_PREFIX_SUMMARIZATION_PROMPT = """This is the PREFIX of a turn that was too large to keep. The SUFFIX (recent work) is retained.

Summarize the prefix to provide context for the retained suffix:

## Original Request
[What did the user ask for in this turn?]

## Early Progress
- [Key decisions and work done in the prefix]

## Context for Suffix
- [Information needed to understand the retained recent work]

Be concise. Focus on what's needed to understand the kept suffix."""
def convert_messages_for_openai(messages: list[dict[str, Any]], system_prompt: str, config: AppConfig) -> list[dict[str, Any]]:
    params: list[dict[str, Any]] = []
    if system_prompt:
        params.append({"role": "system", "content": sanitize_surrogates(system_prompt)})
    transformed = transform_messages_for_replay(messages, config)
    for msg in transformed:
        role = msg.get("role")
        if role == "user":
            content = msg.get("content")
            if isinstance(content, str):
                params.append({"role": "user", "content": sanitize_surrogates(content)})
            else:
                blocks = []
                for item in content or []:
                    if item.get("type") == "text":
                        blocks.append({"type": "text", "text": sanitize_surrogates(item.get("text", ""))})
                    elif item.get("type") == "image":
                        blocks.append({"type": "image_url", "image_url": {"url": f"data:{item.get('mimeType')};base64,{item.get('data')}"}})
                if blocks:
                    params.append({"role": "user", "content": blocks})
        elif role == "assistant":
            if msg.get("stopReason") in {"error", "aborted"}:
                continue
            assistant_msg: dict[str, Any] = {"role": "assistant", "content": None}
            text = "".join(block.get("text", "") for block in msg.get("content", []) if block.get("type") == "text" and block.get("text", "").strip())
            if text:
                assistant_msg["content"] = sanitize_surrogates(text)
            thinking_blocks = [
                block
                for block in msg.get("content", [])
                if block.get("type") == "thinking" and isinstance(block.get("thinking"), str) and block.get("thinking", "").strip()
            ]
            if thinking_blocks:
                thinking_field = thinking_blocks[0].get("thinkingSignature") or "reasoning_content"
                assistant_msg[thinking_field] = sanitize_surrogates("\n".join(block.get("thinking", "") for block in thinking_blocks))
            tool_calls = [block for block in msg.get("content", []) if block.get("type") == "toolCall"]
            if tool_calls:
                assistant_msg["tool_calls"] = [
                    {
                        "id": call["id"],
                        "type": "function",
                        "function": {"name": call["name"], "arguments": json.dumps(call.get("arguments", {}), ensure_ascii=False, separators=(",", ":"))},
                    }
                    for call in tool_calls
                ]
            if config.model.thinking_enabled and assistant_msg.get("reasoning_content") is None:
                assistant_msg["reasoning_content"] = ""
            has_content = assistant_msg.get("content") not in (None, "")
            if has_content or assistant_msg.get("tool_calls"):
                params.append(assistant_msg)
        elif role == "toolResult":
            content = tool_result_text_content(msg)
            params.append({"role": "tool", "content": sanitize_surrogates(content), "tool_call_id": msg.get("toolCallId")})
            continue
        elif role == "compactionSummary":
            params.append(
                {
                    "role": "user",
                    "content": [{"type": "text", "text": COMPACTION_SUMMARY_PREFIX + msg.get("summary", "") + COMPACTION_SUMMARY_SUFFIX}],
                }
            )
    return params


def transform_messages_for_replay(messages: list[dict[str, Any]], config: AppConfig) -> list[dict[str, Any]]:
    result = []
    pending_tool_calls: list[dict[str, Any]] = []
    existing_tool_result_ids: set[str] = set()

    def insert_synthetic_tool_results() -> None:
        nonlocal pending_tool_calls, existing_tool_result_ids
        for tool_call in pending_tool_calls:
            if tool_call.get("id") not in existing_tool_result_ids:
                result.append(
                    {
                        "role": "toolResult",
                        "toolCallId": tool_call.get("id"),
                        "toolName": tool_call.get("name"),
                        "content": [{"type": "text", "text": "No result provided"}],
                        "isError": True,
                        "timestamp": now_ms(),
                    }
                )
        pending_tool_calls = []
        existing_tool_result_ids = set()

    for msg in messages:
        role = msg.get("role")
        if role == "assistant":
            insert_synthetic_tool_results()
            if msg.get("stopReason") in {"error", "aborted"}:
                continue
            pending_tool_calls = [block for block in msg.get("content", []) if block.get("type") == "toolCall"]
            result.append(msg)
        elif role == "toolResult":
            existing_tool_result_ids.add(msg.get("toolCallId"))
            result.append(downgrade_tool_result_images(msg, config))
        elif role == "user":
            insert_synthetic_tool_results()
            result.append(msg)
        else:
            result.append(msg)
    insert_synthetic_tool_results()
    return result


def downgrade_tool_result_images(msg: dict[str, Any], config: AppConfig) -> dict[str, Any]:
    content = msg.get("content")
    if not isinstance(content, list):
        return msg
    next_content = []
    previous_was_placeholder = False
    for block in content:
        if block.get("type") == "image":
            if not previous_was_placeholder:
                next_content.append({"type": "text", "text": "(tool image omitted: model does not support images)"})
            previous_was_placeholder = True
            continue
        next_content.append(block)
        previous_was_placeholder = block.get("text") == "(tool image omitted: model does not support images)"
    return {**msg, "content": next_content}


def tool_result_text_content(msg: dict[str, Any]) -> str:
    content = msg.get("content") or []
    return "\n".join(block.get("text", "") for block in content if block.get("type") == "text")


def assistant_from_response(response: dict[str, Any], config: AppConfig) -> dict[str, Any]:
    choice = (response.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    content_blocks: list[dict[str, Any]] = []
    reasoning = message.get("reasoning_content") or message.get("reasoning") or message.get("reasoning_text")
    if isinstance(reasoning, str) and reasoning:
        content_blocks.append({"type": "thinking", "thinking": reasoning, "thinkingSignature": "reasoning_content"})
    content = message.get("content")
    if isinstance(content, str) and content:
        content_blocks.append({"type": "text", "text": content})
    for tool_call in message.get("tool_calls") or []:
        function = tool_call.get("function") or {}
        content_blocks.append(
            {
                "type": "toolCall",
                "id": tool_call.get("id") or str(uuid.uuid4()),
                "name": function.get("name") or "",
                "arguments": parse_tool_arguments(function.get("arguments") or ""),
            }
        )
    usage = parse_usage(response.get("usage"), config)
    finish_reason = choice.get("finish_reason")
    stop_reason, error_message = map_stop_reason(finish_reason)
    assistant = {
        "role": "assistant",
        "content": content_blocks,
        "api": "openai-completions",
        "provider": config.model.provider,
        "model": config.model.id,
        "usage": usage,
        "stopReason": stop_reason,
        "timestamp": now_ms(),
    }
    if response.get("id"):
        assistant["responseId"] = response["id"]
    if error_message:
        assistant["errorMessage"] = error_message
    return assistant


def parse_tool_arguments(value: str) -> dict[str, Any]:
    if not value or not value.strip():
        return {}
    try:
        parsed = json.loads(repair_json(value))
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def map_stop_reason(reason: str | None) -> tuple[str, str | None]:
    if reason in (None, "stop", "end"):
        return "stop", None
    if reason == "length":
        return "length", None
    if reason in {"function_call", "tool_calls"}:
        return "toolUse", None
    if reason == "content_filter":
        return "error", "Provider finish_reason: content_filter"
    if reason == "network_error":
        return "error", "Provider finish_reason: network_error"
    return "error", f"Provider finish_reason: {reason}"


def parse_usage(raw: dict[str, Any] | None, config: AppConfig) -> dict[str, Any]:
    if not raw:
        return EMPTY_USAGE.copy()
    prompt_tokens = raw.get("prompt_tokens") or 0
    details = raw.get("prompt_tokens_details") or {}
    reported_cached = details.get("cached_tokens") or raw.get("prompt_cache_hit_tokens") or 0
    cache_write = details.get("cache_write_tokens") or 0
    cache_read = max(0, reported_cached - cache_write) if cache_write > 0 else reported_cached
    input_tokens = max(0, prompt_tokens - cache_read - cache_write)
    output_tokens = raw.get("completion_tokens") or 0
    usage = {
        "input": input_tokens,
        "output": output_tokens,
        "cacheRead": cache_read,
        "cacheWrite": cache_write,
        "totalTokens": input_tokens + output_tokens + cache_read + cache_write,
        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": 0},
    }
    pricing = config.model.pricing_per_million_tokens
    usage["cost"]["input"] = input_tokens * pricing.get("input", 0.0) / 1_000_000
    usage["cost"]["output"] = output_tokens * pricing.get("output", 0.0) / 1_000_000
    usage["cost"]["cacheRead"] = cache_read * pricing.get("cache_read", 0.0) / 1_000_000
    usage["cost"]["cacheWrite"] = cache_write * pricing.get("cache_write", 0.0) / 1_000_000
    usage["cost"]["total"] = usage["cost"]["input"] + usage["cost"]["output"] + usage["cost"]["cacheRead"] + usage["cost"]["cacheWrite"]
    return usage


def calculate_context_tokens(usage: dict[str, Any]) -> int:
    return int(usage.get("totalTokens") or usage.get("input", 0) + usage.get("output", 0) + usage.get("cacheRead", 0) + usage.get("cacheWrite", 0))


def estimate_tokens(message: dict[str, Any]) -> int:
    chars = 0
    role = message.get("role")
    if role == "user":
        content = message.get("content")
        if isinstance(content, str):
            chars = len(content)
        elif isinstance(content, list):
            chars = sum(len(block.get("text", "")) for block in content if block.get("type") == "text")
    elif role == "assistant":
        for block in message.get("content", []):
            if block.get("type") == "text":
                chars += len(block.get("text", ""))
            elif block.get("type") == "thinking":
                chars += len(block.get("thinking", ""))
            elif block.get("type") == "toolCall":
                chars += len(block.get("name", "")) + len(json.dumps(block.get("arguments", {}), ensure_ascii=False))
    elif role == "toolResult":
        chars = len(tool_result_text_content(message))
    elif role == "compactionSummary":
        chars = len(message.get("summary", ""))
    return math.ceil(chars / 4)


def estimate_context_tokens(messages: list[dict[str, Any]]) -> dict[str, int | None]:
    last_usage_index = None
    usage_tokens = 0
    for index in range(len(messages) - 1, -1, -1):
        msg = messages[index]
        if msg.get("role") == "assistant" and msg.get("stopReason") not in {"aborted", "error"} and msg.get("usage"):
            last_usage_index = index
            usage_tokens = calculate_context_tokens(msg["usage"])
            break
    if last_usage_index is None:
        estimated = sum(estimate_tokens(message) for message in messages)
        return {"tokens": estimated, "usageTokens": 0, "trailingTokens": estimated, "lastUsageIndex": None}
    trailing = sum(estimate_tokens(messages[index]) for index in range(last_usage_index + 1, len(messages)))
    return {"tokens": usage_tokens + trailing, "usageTokens": usage_tokens, "trailingTokens": trailing, "lastUsageIndex": last_usage_index}


def prepare_compaction(entries: list[dict[str, Any]], settings: dict[str, Any]) -> dict[str, Any] | None:
    if entries and entries[-1].get("type") == "compaction":
        return None
    prev_compaction_index = -1
    for index in range(len(entries) - 1, -1, -1):
        if entries[index].get("type") == "compaction":
            prev_compaction_index = index
            break
    previous_summary = None
    boundary_start = 0
    if prev_compaction_index >= 0:
        previous = entries[prev_compaction_index]
        previous_summary = previous.get("summary")
        first_kept = next((i for i, entry in enumerate(entries) if entry.get("id") == previous.get("firstKeptEntryId")), -1)
        boundary_start = first_kept if first_kept >= 0 else prev_compaction_index + 1
    boundary_end = len(entries)
    tokens_before = estimate_context_tokens(build_session_context(entries))["tokens"]
    cut_point = find_cut_point(entries, boundary_start, boundary_end, int(settings["keepRecentTokens"]))
    first_kept_entry = entries[cut_point["firstKeptEntryIndex"]] if entries else None
    if not first_kept_entry or not first_kept_entry.get("id"):
        return None
    history_end = cut_point["turnStartIndex"] if cut_point["isSplitTurn"] else cut_point["firstKeptEntryIndex"]
    messages_to_summarize = [message for entry in entries[boundary_start:history_end] if (message := get_message_from_entry_for_compaction(entry))]
    turn_prefix_messages = []
    if cut_point["isSplitTurn"]:
        turn_prefix_messages = [
            message
            for entry in entries[cut_point["turnStartIndex"] : cut_point["firstKeptEntryIndex"]]
            if (message := get_message_from_entry_for_compaction(entry))
        ]
    file_ops = extract_file_operations(messages_to_summarize, entries, prev_compaction_index)
    if cut_point["isSplitTurn"]:
        for message in turn_prefix_messages:
            extract_file_ops_from_message(message, file_ops)
    return {
        "firstKeptEntryId": first_kept_entry["id"],
        "messagesToSummarize": messages_to_summarize,
        "turnPrefixMessages": turn_prefix_messages,
        "isSplitTurn": cut_point["isSplitTurn"],
        "tokensBefore": tokens_before,
        "previousSummary": previous_summary,
        "fileOps": file_ops,
        "settings": settings,
    }


def find_cut_point(entries: list[dict[str, Any]], start_index: int, end_index: int, keep_recent_tokens: int) -> dict[str, Any]:
    cut_points = find_valid_cut_points(entries, start_index, end_index)
    if not cut_points:
        return {"firstKeptEntryIndex": start_index, "turnStartIndex": -1, "isSplitTurn": False}
    accumulated = 0
    cut_index = cut_points[0]
    for index in range(end_index - 1, start_index - 1, -1):
        entry = entries[index]
        if entry.get("type") != "message":
            continue
        accumulated += estimate_tokens(entry["message"])
        if accumulated >= keep_recent_tokens:
            for cut_point in cut_points:
                if cut_point >= index:
                    cut_index = cut_point
                    break
            break
    while cut_index > start_index:
        previous = entries[cut_index - 1]
        if previous.get("type") in {"compaction", "message"}:
            break
        cut_index -= 1
    cut_entry = entries[cut_index]
    is_user = cut_entry.get("type") == "message" and cut_entry.get("message", {}).get("role") == "user"
    turn_start = -1 if is_user else find_turn_start_index(entries, cut_index, start_index)
    return {"firstKeptEntryIndex": cut_index, "turnStartIndex": turn_start, "isSplitTurn": (not is_user and turn_start != -1)}


def find_valid_cut_points(entries: list[dict[str, Any]], start_index: int, end_index: int) -> list[int]:
    cut_points = []
    for index in range(start_index, end_index):
        entry = entries[index]
        if entry.get("type") == "message":
            role = entry.get("message", {}).get("role")
            if role in {"user", "assistant", "custom", "bashExecution", "branchSummary", "compactionSummary"}:
                cut_points.append(index)
        elif entry.get("type") in {"branch_summary", "custom_message"}:
            cut_points.append(index)
    return cut_points


def find_turn_start_index(entries: list[dict[str, Any]], entry_index: int, start_index: int) -> int:
    for index in range(entry_index, start_index - 1, -1):
        entry = entries[index]
        if entry.get("type") in {"branch_summary", "custom_message"}:
            return index
        if entry.get("type") == "message" and entry.get("message", {}).get("role") in {"user", "bashExecution"}:
            return index
    return -1


def build_session_context(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    compaction = next((entry for entry in reversed(entries) if entry.get("type") == "compaction"), None)
    messages: list[dict[str, Any]] = []
    if compaction:
        messages.append(
            {
                "role": "compactionSummary",
                "summary": compaction.get("summary", ""),
                "tokensBefore": compaction.get("tokensBefore"),
                "timestamp": parse_timestamp_ms(compaction.get("timestamp")),
            }
        )
        compaction_index = entries.index(compaction)
        found_first_kept = False
        for entry in entries[:compaction_index]:
            if entry.get("id") == compaction.get("firstKeptEntryId"):
                found_first_kept = True
            if found_first_kept:
                message = get_message_from_entry(entry)
                if message:
                    messages.append(message)
        for entry in entries[compaction_index + 1 :]:
            message = get_message_from_entry(entry)
            if message:
                messages.append(message)
        return messages
    for entry in entries:
        message = get_message_from_entry(entry)
        if message:
            messages.append(message)
    return messages


def get_message_from_entry(entry: dict[str, Any]) -> dict[str, Any] | None:
    if entry.get("type") == "message":
        return entry.get("message")
    if entry.get("type") == "compaction":
        return {
            "role": "compactionSummary",
            "summary": entry.get("summary", ""),
            "tokensBefore": entry.get("tokensBefore"),
            "timestamp": parse_timestamp_ms(entry.get("timestamp")),
        }
    return None


def get_message_from_entry_for_compaction(entry: dict[str, Any]) -> dict[str, Any] | None:
    if entry.get("type") == "compaction":
        return None
    return get_message_from_entry(entry)


def extract_file_operations(messages: list[dict[str, Any]], entries: list[dict[str, Any]], prev_compaction_index: int) -> dict[str, set[str]]:
    file_ops = {"read": set(), "written": set(), "edited": set()}
    if prev_compaction_index >= 0:
        previous = entries[prev_compaction_index]
        details = previous.get("details") if not previous.get("fromHook") else None
        if isinstance(details, dict):
            file_ops["read"].update(details.get("readFiles") or [])
            file_ops["edited"].update(details.get("modifiedFiles") or [])
    for message in messages:
        extract_file_ops_from_message(message, file_ops)
    return file_ops


def extract_file_ops_from_message(message: dict[str, Any], file_ops: dict[str, set[str]]) -> None:
    if message.get("role") != "assistant":
        return
    for block in message.get("content", []):
        if block.get("type") != "toolCall":
            continue
        args = block.get("arguments") or {}
        path = args.get("path") if isinstance(args, dict) else None
        if not isinstance(path, str):
            continue
        if block.get("name") == "read":
            file_ops["read"].add(path)
        elif block.get("name") == "write":
            file_ops["written"].add(path)
        elif block.get("name") == "edit":
            file_ops["edited"].add(path)


def compute_file_lists(file_ops: dict[str, set[str]]) -> tuple[list[str], list[str]]:
    modified = set(file_ops["edited"]) | set(file_ops["written"])
    read_only = sorted(path for path in file_ops["read"] if path not in modified)
    return read_only, sorted(modified)


def format_file_operations(read_files: list[str], modified_files: list[str]) -> str:
    sections = []
    if read_files:
        sections.append(f"<read-files>\n{chr(10).join(read_files)}\n</read-files>")
    if modified_files:
        sections.append(f"<modified-files>\n{chr(10).join(modified_files)}\n</modified-files>")
    if not sections:
        return ""
    return "\n\n" + "\n\n".join(sections)


def convert_to_llm(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for message in messages:
        role = message.get("role")
        if role == "compactionSummary":
            result.append(
                {
                    "role": "user",
                    "content": [{"type": "text", "text": COMPACTION_SUMMARY_PREFIX + message.get("summary", "") + COMPACTION_SUMMARY_SUFFIX}],
                    "timestamp": message.get("timestamp"),
                }
            )
        elif role in {"user", "assistant", "toolResult"}:
            result.append(message)
    return result


def serialize_conversation(messages: list[dict[str, Any]]) -> str:
    parts = []
    for msg in messages:
        role = msg.get("role")
        if role == "user":
            content = msg.get("content")
            if isinstance(content, str):
                text = content
            else:
                text = "".join(block.get("text", "") for block in content or [] if block.get("type") == "text")
            if text:
                parts.append(f"[User]: {text}")
        elif role == "assistant":
            text_parts = []
            thinking_parts = []
            tool_calls = []
            for block in msg.get("content", []):
                if block.get("type") == "text":
                    text_parts.append(block.get("text", ""))
                elif block.get("type") == "thinking":
                    thinking_parts.append(block.get("thinking", ""))
                elif block.get("type") == "toolCall":
                    args = block.get("arguments") or {}
                    args_str = ", ".join(f"{key}={json_stringify_for_prompt(value)}" for key, value in args.items())
                    tool_calls.append(f"{block.get('name')}({args_str})")
            if thinking_parts:
                parts.append(f"[Assistant thinking]: {chr(10).join(thinking_parts)}")
            if text_parts:
                parts.append(f"[Assistant]: {chr(10).join(text_parts)}")
            if tool_calls:
                parts.append(f"[Assistant tool calls]: {'; '.join(tool_calls)}")
        elif role == "toolResult":
            content = "".join(block.get("text", "") for block in msg.get("content", []) if block.get("type") == "text")
            if content:
                parts.append(f"[Tool result]: {truncate_for_summary(content, 2000)}")
    return "\n\n".join(parts)


def truncate_for_summary(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return f"{text[:max_chars]}\n\n[... {len(text) - max_chars} more characters truncated]"


def json_stringify_for_prompt(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def effective_tools(agent: Agent):
    return list(agent.tools)


def effective_tool_names(agent: Agent) -> list[str]:
    return [tool.name for tool in effective_tools(agent)]


def build_tool_definitions(cwd: Path, agent: Agent) -> list[ToolDefinition]:
    return build_tool_definitions_for_specs(cwd, effective_tools(agent))


def build_system_prompt(
    *,
    cwd: Path,
    selected_tools: list[str],
    tool_snippets: dict[str, str],
    prompt_guidelines: list[str],
    custom_prompt: str | None,
    append_system_prompt: str | None,
    context_files: list[dict[str, str]],
    tool_labels: list[str] | None = None,
) -> str:
    prompt_cwd = str(cwd).replace("\\", "/")
    date = datetime.now().strftime("%Y-%m-%d")
    append_section = f"\n\n{append_system_prompt}" if append_system_prompt else ""
    system_prompt_template = default_system_prompt()
    if custom_prompt and custom_prompt != system_prompt_template:
        prompt = custom_prompt
        if append_section:
            prompt += append_section
        prompt = append_project_context(prompt, context_files)
        prompt += f"\nCurrent date: {date}"
        prompt += f"\nCurrent working directory: {prompt_cwd}"
        return prompt

    visible_tools = [name for name in selected_tools if tool_snippets.get(name)]
    tools_list = "\n".join(f"- {name}: {tool_snippets[name]}" for name in visible_tools) if visible_tools else "(none)"
    guidelines_list: list[str] = []
    guidelines_set: set[str] = set()

    def add_guideline(guideline: str) -> None:
        if guideline in guidelines_set:
            return
        guidelines_set.add(guideline)
        guidelines_list.append(guideline)

    tool_capabilities = tool_labels or selected_tools
    has_bash = "bash" in tool_capabilities
    has_grep = "grep" in tool_capabilities
    has_find = "find" in tool_capabilities
    has_ls = "ls" in tool_capabilities
    if has_bash and not has_grep and not has_find and not has_ls:
        add_guideline("Use bash for file operations like ls, rg, find")
    elif has_bash and (has_grep or has_find or has_ls):
        add_guideline("Prefer grep/find/ls tools over bash for file exploration (faster, respects .gitignore)")
    for guideline in prompt_guidelines:
        normalized = guideline.strip()
        if normalized:
            add_guideline(normalized)
    add_guideline("Be concise in your responses")
    add_guideline("Show file paths clearly when working with files")

    readme_path, docs_path, examples_path = agent_documentation_paths()
    prompt = system_prompt_template.format(
        tools_list=tools_list,
        guidelines="\n".join(f"- {guideline}" for guideline in guidelines_list),
        readme_path=readme_path,
        docs_path=docs_path,
        examples_path=examples_path,
    )
    if append_section:
        prompt += append_section
    prompt = append_project_context(prompt, context_files)
    prompt += f"\nCurrent date: {date}"
    prompt += f"\nCurrent working directory: {prompt_cwd}"
    return prompt


def append_project_context(prompt: str, context_files: list[dict[str, str]]) -> str:
    if not context_files:
        return prompt
    prompt += "\n\n# Project Context\n\n"
    prompt += "Project-specific instructions and guidelines:\n\n"
    for context_file in context_files:
        prompt += f"## {context_file['path']}\n\n{context_file['content']}\n\n"
    return prompt


def agent_documentation_paths() -> tuple[str, str, str]:
    base = Path(__file__).resolve().parents[2] / "pi-coding-agent-compat"
    return (str((base / "README.md").resolve()), str((base / "docs").resolve()), str((base / "examples").resolve()))


def build_agent_system_prompt(
    *,
    cwd: Path,
    selected_tools: list[str],
    tool_snippets: dict[str, str],
    prompt_guidelines: list[str],
    custom_prompt: str | None,
    append_system_prompt: str | None,
    context_files: list[dict[str, str]],
    tool_labels: list[str] | None = None,
) -> str:
    return build_system_prompt(
        cwd=cwd,
        selected_tools=selected_tools,
        tool_labels=tool_labels or selected_tools,
        tool_snippets=tool_snippets,
        prompt_guidelines=prompt_guidelines,
        custom_prompt=custom_prompt,
        append_system_prompt=append_system_prompt,
        context_files=context_files,
    )


def resolve_prompt_input(input_value: str | None, cwd: Path) -> str | None:
    if not input_value:
        return None
    if "\n" in input_value:
        return input_value
    path = Path(input_value)
    if not path.is_absolute():
        path = cwd / path
    try:
        exists = path.exists()
    except OSError:
        exists = False
    if exists:
        try:
            return path.read_text(encoding="utf-8")
        except Exception:
            return input_value
    return input_value


def load_project_context_files(cwd: Path, agent_dir: Path) -> list[dict[str, str]]:
    context_files: list[dict[str, str]] = []
    seen: set[Path] = set()
    global_context = load_context_file_from_dir(agent_dir)
    if global_context:
        context_files.append(global_context)
        seen.add(Path(global_context["path"]))
    ancestor_context_files = []
    current = cwd.resolve()
    root = Path("/")
    while True:
        context_file = load_context_file_from_dir(current)
        if context_file and Path(context_file["path"]) not in seen:
            ancestor_context_files.insert(0, context_file)
            seen.add(Path(context_file["path"]))
        if current == root:
            break
        parent = current.parent
        if parent == current:
            break
        current = parent
    context_files.extend(ancestor_context_files)
    return context_files


def load_context_file_from_dir(directory: Path) -> dict[str, str] | None:
    for filename in ("AGENTS.md", "CLAUDE.md"):
        path = directory / filename
        if path.exists():
            try:
                return {"path": str(path), "content": path.read_text(encoding="utf-8")}
            except Exception:
                return None
    return None

CURRENT_SESSION_VERSION = 3


class LocalAgentHarness:
    def __init__(self, definition: Agent | None = None):
        self.definition = definition

    def metadata(self) -> dict[str, Any]:
        return {
            "implementation": "local-python-agent",
            "compat_version": (self.definition or Agent()).version,
            "api": "openai-completions",
            "transport": "non-streaming",
            "notes": (
                "Self-contained Python terminal-agent harness. "
                "The default agent preserves the previous model-facing system prompt, built-in tool schemas, tool result "
                "message format, DeepSeek V4 compatibility fields, and compaction prompts without "
                "depending on an external agent package."
            ),
        }

    def rollout_metadata(self, task: TaskSpec, config: AppConfig, rollout_dir: Path) -> dict[str, Any]:
        agent_config_dir = rollout_dir / "agent"
        agent_config_dir.mkdir(parents=True, exist_ok=True)
        definition = self._definition_from_config(config)
        tools = build_tool_definitions(task.workspace_dir, definition)
        system_prompt = build_resolved_system_prompt(task, config, agent_config_dir, definition)
        return {
            "system_prompt_resolved": system_prompt,
            "definition": agent_to_dict(definition),
            "tools_resolved": [tool.api_definition() for tool in tools],
            "tool_names_resolved": [tool.name for tool in tools],
        }

    def run(self, task: TaskSpec, config: AppConfig, recorder_base_url: str, rollout_dir: Path) -> HarnessResult:
        agent = config.agent
        agent_config_dir = rollout_dir / "agent"
        session_dir = rollout_dir / "sessions"
        agent_config_dir.mkdir(parents=True, exist_ok=True)
        session_dir.mkdir(parents=True, exist_ok=True)
        self._write_models_json(config, recorder_base_url, agent_config_dir)
        definition = self._definition_from_config(config)

        input_path = rollout_dir / "agent-input.json"
        write_json(
            input_path,
            {
                "config": config.to_dict(),
                "task": _task_to_payload(task),
                "agent_definition": agent_to_dict(definition),
                "recorder_base_url": recorder_base_url,
                "agent_config_dir": str(agent_config_dir),
                "session_dir": str(session_dir),
            },
        )

        stdout_path = rollout_dir / "agent-events.jsonl"
        stderr_path = rollout_dir / "agent-stderr.txt"
        command = self._build_command(input_path)
        env = os.environ.copy()
        repo_root = str(Path(__file__).resolve().parents[2])
        env["PYTHONPATH"] = repo_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["TERMINAL_AGENT_CONFIG_DIR"] = str(agent_config_dir)
        env["TERMINAL_AGENT_TELEMETRY"] = "0"
        env["TERMINAL_AGENT_RECORDER_API_KEY"] = "record-only"

        started_at = utc_now()
        start_ms = monotonic_ms()
        exit_code: int | None = None
        error: str | None = None
        status = "success"
        stdout_stats: dict[str, Any] = {}
        stderr_stats: dict[str, Any] = {}
        try:
            process = subprocess.Popen(
                command,
                cwd=task.workspace_dir,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
            stdout_thread = threading.Thread(
                target=_capture_stream,
                args=(process.stdout, stdout_path, agent.output_capture_max_bytes, stdout_stats),
                name="agent-stdout-capture",
                daemon=True,
            )
            stderr_thread = threading.Thread(
                target=_capture_stream,
                args=(process.stderr, stderr_path, agent.output_capture_max_bytes, stderr_stats),
                name="agent-stderr-capture",
                daemon=True,
            )
            stdout_thread.start()
            stderr_thread.start()
            try:
                exit_code = process.wait(timeout=agent.timeout_seconds)
            except subprocess.TimeoutExpired:
                terminate_process_group(process, signal.SIGTERM)
                try:
                    exit_code = process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    terminate_process_group(process, signal.SIGKILL)
                    exit_code = process.wait(timeout=30)
                    error = f"Local agent harness timed out after {agent.timeout_seconds} seconds and required SIGKILL"
                else:
                    error = f"Local agent harness timed out after {agent.timeout_seconds} seconds"
                finally:
                    status = "timeout"
            finally:
                stdout_thread.join(timeout=30)
                stderr_thread.join(timeout=30)
        except FileNotFoundError as exc:
            status = "error"
            error = str(exc)
        except Exception as exc:  # pragma: no cover - safety net for long live runs
            status = "error"
            error = repr(exc)

        if status == "success" and exit_code != 0:
            status = "error"
            error = f"Local agent harness exited with code {exit_code}"

        ended_at = utc_now()
        return HarnessResult(
            status=status,
            exit_code=exit_code,
            started_at=started_at,
            ended_at=ended_at,
            duration_ms=monotonic_ms() - start_ms,
            command=command,
            cwd=str(task.workspace_dir),
            stdout_path=str(stdout_path),
            stderr_path=str(stderr_path),
            events_path=str(stdout_path),
            session_dir=str(session_dir),
            error=error,
            extra={
                "agent_config_dir": str(agent_config_dir),
                "models_json": str(agent_config_dir / "models.json"),
                "child_input": str(input_path),
                "stdout_capture": stdout_stats,
                "stderr_capture": stderr_stats,
            },
        )

    def _write_models_json(self, config: AppConfig, recorder_base_url: str, agent_config_dir: Path) -> None:
        models_json: dict[str, Any] = {
            "providers": {
                config.agent.provider: {
                    "baseUrl": recorder_base_url.rstrip("/"),
                    "apiKey": "TERMINAL_AGENT_RECORDER_API_KEY",
                    "modelOverrides": {
                        config.model.id: {
                            "contextWindow": config.model.context_window,
                            "maxTokens": config.model.max_tokens,
                            "compat": {
                                "supportsDeveloperRole": False,
                                "requiresReasoningContentOnAssistantMessages": True,
                                "thinkingFormat": "deepseek",
                                "reasoningEffortMap": {
                                    "minimal": "high",
                                    "low": "high",
                                    "medium": "high",
                                    "high": "high",
                                    "xhigh": "max",
                                    "max": "max",
                                },
                            },
                            "cost": {
                                "input": config.model.pricing_per_million_tokens.get("input", 0.0),
                                "output": config.model.pricing_per_million_tokens.get("output", 0.0),
                                "cacheRead": config.model.pricing_per_million_tokens.get("cache_read", 0.0),
                                "cacheWrite": config.model.pricing_per_million_tokens.get("cache_write", 0.0),
                            },
                        }
                    },
                }
            }
        }
        write_json(agent_config_dir / "models.json", models_json)

    def _build_command(self, input_path: Path) -> list[str]:
        return [sys.executable, "-m", "terminal_agent_data_gen.harnesses.agent", "--child", str(input_path)]

    def _definition_from_config(self, config: AppConfig) -> Agent:
        return agent_from_config(config.agent, self.definition)


def build_resolved_system_prompt(
    task: TaskSpec,
    config: AppConfig,
    agent_config_dir: Path,
    definition: Agent | None = None,
) -> str:
    definition = definition or agent_from_config(config.agent)
    selected_tools = effective_tool_names(definition)
    tools = build_tool_definitions(task.workspace_dir, definition)
    tool_snippets = {tool.name: tool.prompt_snippet for tool in tools if tool.prompt_snippet}
    prompt_guidelines: list[str] = []
    for tool in tools:
        prompt_guidelines.extend(tool.prompt_guidelines)

    custom_prompt = resolve_prompt_input(definition.system_prompt, task.workspace_dir)
    append_values = [resolve_prompt_input(value, task.workspace_dir) for value in definition.append_system_prompt]
    append_system_prompt = "\n\n".join(value for value in append_values if value is not None) or None
    context_files = load_project_context_files(task.workspace_dir, agent_config_dir) if config.agent.context_files else []
    return build_agent_system_prompt(
        cwd=task.workspace_dir,
        selected_tools=selected_tools,
        tool_labels=[tool.label for tool in tools],
        tool_snippets=tool_snippets,
        prompt_guidelines=prompt_guidelines,
        custom_prompt=custom_prompt,
        append_system_prompt=append_system_prompt,
        context_files=context_files,
    )


class LocalAgentRuntime:
    def __init__(
        self,
        task: TaskSpec,
        config: AppConfig,
        recorder_base_url: str,
        agent_config_dir: Path,
        session_dir: Path,
        definition: Agent | None = None,
    ):
        self.task = task
        self.config = config
        self.recorder_base_url = recorder_base_url.rstrip("/")
        self.agent_config_dir = agent_config_dir
        self.definition = definition or agent_from_config(config.agent)
        self.session = SessionLog(task.workspace_dir, session_dir)
        self.messages: list[dict[str, Any]] = []
        self.entries: list[dict[str, Any]] = []
        self.last_assistant_message: dict[str, Any] | None = None
        self.system_prompt = self._build_system_prompt()
        self.tools = self._build_tools()
        self.client = httpx.Client(timeout=httpx.Timeout(config.recorder.forward_timeout_seconds))
        self._emit(self.session.header)

    def close(self) -> None:
        self.client.close()

    def run(self) -> None:
        try:
            self._emit({"type": "agent_start"})
            self._emit({"type": "turn_start"})
            user_message = {"role": "user", "content": [{"type": "text", "text": self.task.prompt}], "timestamp": now_ms()}
            self._append_message(user_message, emit=True)
            self._run_loop()
        finally:
            self.close()

    def _run_loop(self) -> None:
        first_inner = True
        while True:
            if not first_inner:
                self._emit({"type": "turn_start"})
            first_inner = False
            assistant = self._chat_assistant(self.messages, self.system_prompt, self.tools)
            self._append_message(assistant, emit=True)
            self.last_assistant_message = assistant
            if assistant.get("stopReason") in {"error", "aborted"}:
                self._emit({"type": "turn_end", "message": assistant, "toolResults": []})
                self._emit({"type": "agent_end", "messages": self.messages[:]})
                return

            tool_calls = [block for block in assistant.get("content", []) if block.get("type") == "toolCall"]
            if not tool_calls:
                self._emit({"type": "turn_end", "message": assistant, "toolResults": []})
                self._emit({"type": "agent_end", "messages": self.messages[:]})
                self._check_compaction(assistant)
                return

            tool_results = self._execute_tool_batch(assistant, tool_calls)
            for result in tool_results:
                self._append_message(result, emit=True)
            self._emit({"type": "turn_end", "message": assistant, "toolResults": tool_results})
            self._check_compaction(assistant)

    def _build_tools(self) -> list[ToolDefinition]:
        return build_tool_definitions(self.task.workspace_dir, self.definition)

    def _build_system_prompt(self) -> str:
        if self.config.agent.extensions:
            print(
                "Warning: Local agent harness does not execute JavaScript extension files; "
                "extension paths are preserved in metadata but ignored by this default harness.",
                file=sys.stderr,
            )
        return build_resolved_system_prompt(self.task, self.config, self.agent_config_dir, self.definition)

    def _append_message(self, message: dict[str, Any], emit: bool = False) -> None:
        if emit:
            self._emit({"type": "message_start", "message": message})
        self.messages.append(message)
        entry = self.session.append_message(message)
        self.entries.append(entry)
        if emit:
            self._emit({"type": "message_end", "message": message})

    def _emit(self, event: dict[str, Any]) -> None:
        print(json.dumps(event, ensure_ascii=False, separators=(",", ":")), flush=True)

    def _chat_assistant(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str,
        tools: list[ToolDefinition],
        *,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        try:
            response = self._chat_completion(messages, system_prompt, tools, max_tokens=max_tokens)
            return assistant_from_response(response, self.config)
        except Exception as exc:
            return {
                "role": "assistant",
                "content": [{"type": "text", "text": ""}],
                "api": "openai-completions",
                "provider": self.config.model.provider,
                "model": self.config.model.id,
                "usage": EMPTY_USAGE,
                "stopReason": "error",
                "errorMessage": str(exc),
                "timestamp": now_ms(),
            }

    def _chat_completion(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str,
        tools: list[ToolDefinition],
        *,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        payload = self._build_chat_payload(messages, system_prompt, tools, max_tokens=max_tokens)
        response = self.client.post(
            f"{self.recorder_base_url}/chat/completions",
            headers={"authorization": "Bearer record-only", "content-type": "application/json"},
            json=payload,
        )
        response.raise_for_status()
        return response.json()

    def _build_chat_payload(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str,
        tools: list[ToolDefinition],
        *,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.config.model.id,
            "messages": convert_messages_for_openai(messages, system_prompt, self.config),
            "stream": False,
            "store": False,
        }
        token_limit = max_tokens if max_tokens is not None else default_agent_max_tokens(self.config.model.max_tokens)
        if token_limit:
            payload["max_completion_tokens"] = token_limit
        if tools:
            payload["tools"] = [tool.api_definition() for tool in tools]
        if self.config.model.thinking_enabled:
            payload["thinking"] = {"type": "enabled"}
            payload["reasoning_effort"] = map_deepseek_reasoning_effort(self.config.model.reasoning_effort)
        else:
            payload["thinking"] = {"type": "disabled"}
        return payload

    def _execute_tool_batch(self, assistant: dict[str, Any], tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
        tool_by_name = {tool.name: tool for tool in self.tools}
        prepared: list[tuple[dict[str, Any], ToolDefinition | None, dict[str, Any] | None, dict[str, Any] | None]] = []
        immediate: dict[str, tuple[dict[str, Any], bool]] = {}
        for tool_call in tool_calls:
            self._emit(
                {
                    "type": "tool_execution_start",
                    "toolCallId": tool_call.get("id"),
                    "toolName": tool_call.get("name"),
                    "args": tool_call.get("arguments", {}),
                }
            )
            tool = tool_by_name.get(tool_call.get("name"))
            if not tool:
                result = create_error_tool_result(f"Tool {tool_call.get('name')} not found")
                immediate[tool_call["id"]] = (result, True)
                self._emit_tool_execution_end(tool_call, result, True)
                prepared.append((tool_call, None, None, result))
                continue
            try:
                args = tool_call.get("arguments", {})
                if tool.prepare_arguments:
                    args = tool.prepare_arguments(args)
                    tool_call = {**tool_call, "arguments": args}
                validated = validate_tool_arguments(tool, args)
                prepared.append((tool_call, tool, validated, None))
            except Exception as exc:
                result = create_error_tool_result(str(exc))
                immediate[tool_call["id"]] = (result, True)
                self._emit_tool_execution_end(tool_call, result, True)
                prepared.append((tool_call, None, None, result))

        finalized: dict[str, tuple[dict[str, Any], bool]] = dict(immediate)

        def execute_one(item: tuple[dict[str, Any], ToolDefinition | None, dict[str, Any] | None, dict[str, Any] | None]) -> tuple[str, dict[str, Any], bool, dict[str, Any]]:
            tool_call, tool, args, immediate_result = item
            if immediate_result is not None or tool is None or args is None:
                return tool_call["id"], immediate_result or create_error_tool_result("Tool execution failed"), True, tool_call
            try:
                result = tool.execute(args)
                return tool_call["id"], result, False, tool_call
            except Exception as exc:
                return tool_call["id"], create_error_tool_result(str(exc)), True, tool_call

        pending = [item for item in prepared if item[3] is None and item[1] is not None]
        if pending:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(pending)) as executor:
                future_to_call = {executor.submit(execute_one, item): item[0] for item in pending}
                for future in concurrent.futures.as_completed(future_to_call):
                    call_id, result, is_error, call = future.result()
                    finalized[call_id] = (result, is_error)
                    self._emit_tool_execution_end(call, result, is_error)

        tool_result_messages: list[dict[str, Any]] = []
        for tool_call, _tool, _args, _immediate_result in prepared:
            result, is_error = finalized[tool_call["id"]]
            message = {
                "role": "toolResult",
                "toolCallId": tool_call["id"],
                "toolName": tool_call["name"],
                "content": result.get("content", []),
                "details": result.get("details"),
                "isError": is_error,
                "timestamp": now_ms(),
            }
            tool_result_messages.append(message)
        return tool_result_messages

    def _emit_tool_execution_end(self, tool_call: dict[str, Any], result: dict[str, Any], is_error: bool) -> None:
        self._emit(
            {
                "type": "tool_execution_end",
                "toolCallId": tool_call.get("id"),
                "toolName": tool_call.get("name"),
                "result": result,
                "isError": is_error,
            }
        )

    def _check_compaction(self, assistant: dict[str, Any]) -> None:
        settings = {"enabled": True, "reserveTokens": 16384, "keepRecentTokens": 20000}
        context_window = self.config.model.context_window
        usage = assistant.get("usage") or EMPTY_USAGE
        context_tokens = calculate_context_tokens(usage)
        if not settings["enabled"] or context_tokens <= context_window - settings["reserveTokens"]:
            return
        try:
            self._run_auto_compaction(settings)
        except Exception as exc:
            self._emit(
                {
                    "type": "compaction_end",
                    "reason": "threshold",
                    "result": None,
                    "aborted": False,
                    "willRetry": False,
                    "errorMessage": f"Auto-compaction failed: {exc}",
                }
            )

    def _run_auto_compaction(self, settings: dict[str, int | bool]) -> None:
        self._emit({"type": "compaction_start", "reason": "threshold"})
        preparation = prepare_compaction(self.entries, settings)
        if not preparation:
            self._emit(
                {"type": "compaction_end", "reason": "threshold", "result": None, "aborted": False, "willRetry": False}
            )
            return
        result = self._compact(preparation)
        entry = self.session.append_compaction(
            result["summary"], result["firstKeptEntryId"], result["tokensBefore"], result["details"], False
        )
        self.entries.append(entry)
        self.messages = build_session_context(self.entries)
        self._emit(
            {
                "type": "compaction_end",
                "reason": "threshold",
                "result": result,
                "aborted": False,
                "willRetry": False,
            }
        )

    def _compact(self, preparation: dict[str, Any]) -> dict[str, Any]:
        first_kept_entry_id = preparation["firstKeptEntryId"]
        tokens_before = preparation["tokensBefore"]
        messages_to_summarize = preparation["messagesToSummarize"]
        turn_prefix_messages = preparation["turnPrefixMessages"]
        previous_summary = preparation.get("previousSummary")
        reserve_tokens = int(preparation["settings"]["reserveTokens"])
        if preparation["isSplitTurn"] and turn_prefix_messages:
            history = (
                self._generate_summary(messages_to_summarize, reserve_tokens, previous_summary)
                if messages_to_summarize
                else "No prior history."
            )
            turn_prefix = self._generate_turn_prefix_summary(turn_prefix_messages, reserve_tokens)
            summary = f"{history}\n\n---\n\n**Turn Context (split turn):**\n\n{turn_prefix}"
        else:
            summary = self._generate_summary(messages_to_summarize, reserve_tokens, previous_summary)
        read_files, modified_files = compute_file_lists(preparation["fileOps"])
        summary += format_file_operations(read_files, modified_files)
        return {
            "summary": summary,
            "firstKeptEntryId": first_kept_entry_id,
            "tokensBefore": tokens_before,
            "details": {"readFiles": read_files, "modifiedFiles": modified_files},
        }

    def _generate_summary(self, current_messages: list[dict[str, Any]], reserve_tokens: int, previous_summary: str | None) -> str:
        base_prompt = UPDATE_SUMMARIZATION_PROMPT if previous_summary else SUMMARIZATION_PROMPT
        conversation_text = serialize_conversation(convert_to_llm(current_messages))
        prompt_text = f"<conversation>\n{conversation_text}\n</conversation>\n\n"
        if previous_summary:
            prompt_text += f"<previous-summary>\n{previous_summary}\n</previous-summary>\n\n"
        prompt_text += base_prompt
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt_text}], "timestamp": now_ms()}]
        response = self._chat_completion(
            messages,
            SUMMARIZATION_SYSTEM_PROMPT,
            [],
            max_tokens=math.floor(0.8 * reserve_tokens),
        )
        assistant = assistant_from_response(response, self.config)
        if assistant.get("stopReason") == "error":
            raise RuntimeError(f"Summarization failed: {assistant.get('errorMessage') or 'Unknown error'}")
        return "\n".join(block.get("text", "") for block in assistant.get("content", []) if block.get("type") == "text")

    def _generate_turn_prefix_summary(self, messages: list[dict[str, Any]], reserve_tokens: int) -> str:
        conversation_text = serialize_conversation(convert_to_llm(messages))
        prompt_text = f"<conversation>\n{conversation_text}\n</conversation>\n\n{TURN_PREFIX_SUMMARIZATION_PROMPT}"
        summary_messages = [{"role": "user", "content": [{"type": "text", "text": prompt_text}], "timestamp": now_ms()}]
        response = self._chat_completion(
            summary_messages,
            SUMMARIZATION_SYSTEM_PROMPT,
            [],
            max_tokens=math.floor(0.5 * reserve_tokens),
        )
        assistant = assistant_from_response(response, self.config)
        if assistant.get("stopReason") == "error":
            raise RuntimeError(f"Turn prefix summarization failed: {assistant.get('errorMessage') or 'Unknown error'}")
        return "\n".join(block.get("text", "") for block in assistant.get("content", []) if block.get("type") == "text")


class SessionLog:
    def __init__(self, cwd: Path, session_dir: Path):
        self.cwd = cwd
        self.session_dir = session_dir
        self.session_id = str(uuid.uuid4())
        self.leaf_id: str | None = None
        timestamp = datetime.now().isoformat()
        self.header = {
            "type": "session",
            "version": CURRENT_SESSION_VERSION,
            "id": self.session_id,
            "timestamp": timestamp,
            "cwd": str(cwd),
            "parentSession": None,
        }
        session_dir.mkdir(parents=True, exist_ok=True)
        file_timestamp = timestamp.replace(":", "-").replace(".", "-")
        self.path = session_dir / f"{file_timestamp}_{self.session_id}.jsonl"
        self.path.write_text(json.dumps(self.header, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")

    def append_message(self, message: dict[str, Any]) -> dict[str, Any]:
        entry = {
            "type": "message",
            "id": str(uuid.uuid4()),
            "parentId": self.leaf_id,
            "timestamp": datetime.now().isoformat(),
            "message": message,
        }
        self._append(entry)
        return entry

    def append_compaction(
        self,
        summary: str,
        first_kept_entry_id: str,
        tokens_before: int,
        details: dict[str, Any],
        from_hook: bool,
    ) -> dict[str, Any]:
        entry = {
            "type": "compaction",
            "id": str(uuid.uuid4()),
            "parentId": self.leaf_id,
            "timestamp": datetime.now().isoformat(),
            "summary": summary,
            "firstKeptEntryId": first_kept_entry_id,
            "tokensBefore": tokens_before,
            "details": details,
            "fromHook": from_hook,
        }
        self._append(entry)
        return entry

    def _append(self, entry: dict[str, Any]) -> None:
        self.leaf_id = entry["id"]
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")

def _task_to_payload(task: TaskSpec) -> dict[str, Any]:
    data = task.metadata()
    data["prompt"] = task.prompt
    return data


def _task_from_payload(data: dict[str, Any]) -> TaskSpec:
    return TaskSpec(
        task_id=data["task_id"],
        instance_id=data["instance_id"],
        rollout_index=data["rollout_index"],
        category=data["category"],
        archive_path=data["archive_path"],
        archive_member_dir=data["archive_member_dir"],
        source_dir=Path(data["source_dir"]),
        workspace_dir=Path(data["workspace_dir"]),
        instruction=data["instruction"],
        task_toml=data["task_toml"],
        source_files=data["source_files"],
        workspace_files=data["workspace_files"],
        skipped_source_dirs=data["skipped_source_dirs"],
        prompt=data["prompt"],
        decoded_environment_files=data.get("decoded_environment_files", []),
    )


def _run_child(input_path: Path) -> int:
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    config = AppConfig.from_mapping(payload["config"])
    task = _task_from_payload(payload["task"])
    definition = agent_from_dict(payload["agent_definition"]) if payload.get("agent_definition") else None
    agent = LocalAgentRuntime(
        task=task,
        config=config,
        recorder_base_url=payload["recorder_base_url"],
        agent_config_dir=Path(payload["agent_config_dir"]),
        session_dir=Path(payload["session_dir"]),
        definition=definition,
    )
    agent.run()
    return 0


def _capture_stream(stream: Any, path: Path, max_bytes: int | None, stats: dict[str, Any]) -> None:
    total = 0
    written = 0
    truncated = False
    try:
        with path.open("wb") as output:
            while True:
                chunk = stream.read(65536) if stream is not None else b""
                if not chunk:
                    break
                total += len(chunk)
                if max_bytes is None:
                    output.write(chunk)
                    written += len(chunk)
                    continue
                remaining = max_bytes - written
                if remaining > 0:
                    to_write = chunk[:remaining]
                    output.write(to_write)
                    written += len(to_write)
                if written < total:
                    truncated = True
    finally:
        stats.update(
            {
                "limit_bytes": max_bytes,
                "bytes_total": total,
                "bytes_written": written,
                "truncated": truncated,
            }
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--child", type=Path)
    args = parser.parse_args(argv)
    if args.child:
        try:
            return _run_child(args.child)
        except Exception as exc:
            print(str(exc), file=sys.stderr)
            return 1
    parser.error("This module is an internal harness entrypoint.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
