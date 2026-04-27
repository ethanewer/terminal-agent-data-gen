from __future__ import annotations

import json
import math
from typing import Any

from terminal_agent_data_gen.config import AppConfig

from .agent_tools import ToolDefinition, repair_json, sanitize_surrogates, now_ms, parse_timestamp_ms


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
    last_role: str | None = None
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
            last_role = "toolResult"
            continue
        elif role == "compactionSummary":
            params.append(
                {
                    "role": "user",
                    "content": [{"type": "text", "text": COMPACTION_SUMMARY_PREFIX + msg.get("summary", "") + COMPACTION_SUMMARY_SUFFIX}],
                }
            )
        last_role = role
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
