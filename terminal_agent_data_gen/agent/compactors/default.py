from __future__ import annotations

import copy
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..tools import now_ms, parse_timestamp_ms


ConversationHistory = list[dict[str, Any]]
ChatAssistant = Callable[[ConversationHistory, str, int], dict[str, Any]]
TokenCounter = Callable[[ConversationHistory], int]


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
- [Information needed to understand the kept suffix]

Be concise. Focus on what's needed to understand the kept suffix."""


@dataclass
class CompactionContext:
    entries: list[dict[str, Any]]
    settings: dict[str, int | bool]
    chat_assistant: ChatAssistant
    token_counter: TokenCounter | None = None
    result: dict[str, Any] | None = None


def compact_conversation(history: ConversationHistory, context: CompactionContext) -> ConversationHistory | None:
    """Map a conversation history to a compacted conversation history.

    The runtime context supplies persisted session entries and the summarization
    callback, while the returned value is the conversation history used for
    subsequent model calls.
    """
    if history and history[-1].get("role") == "assistant":
        raise ValueError("Compaction input must not end with an assistant message.")
    preparation = prepare_compaction(context.entries, context.settings, token_counter=context.token_counter)
    if not preparation:
        return None
    result = compact_prepared(preparation, context.chat_assistant)
    compacted = build_compacted_context(context.entries, result)
    if compacted and compacted[-1].get("role") == "assistant":
        raise ValueError("Compaction output must not end with an assistant message.")
    context.result = result
    return compacted


def compaction_summary_content(summary: str) -> str:
    return COMPACTION_SUMMARY_PREFIX + summary + COMPACTION_SUMMARY_SUFFIX


def compaction_summary_message_content(message: dict[str, Any]) -> str:
    summary = message.get("summary", "")
    if message.get("summaryFormat") == "raw":
        return summary
    return compaction_summary_content(summary)


def estimate_tokens(message: dict[str, Any], *, include_thinking: bool = True) -> int:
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
            elif include_thinking and block.get("type") == "thinking":
                chars += len(block.get("thinking", ""))
            elif block.get("type") == "toolCall":
                chars += len(block.get("name", "")) + len(json.dumps(block.get("arguments", {}), ensure_ascii=False))
    elif role == "toolResult":
        chars = len(tool_result_text_content(message))
    elif role == "compactionSummary":
        chars = len(message.get("summary", ""))
    return math.ceil(chars / 4)


def assistant_has_tool_call(message: dict[str, Any]) -> bool:
    return any(block.get("type") == "toolCall" for block in message.get("content", []))


def is_user_turn_boundary(message: dict[str, Any]) -> bool:
    return message.get("role") in {"user", "compactionSummary", "bashExecution", "branchSummary", "custom"}


def turn_has_tool_call(messages: ConversationHistory, message_index: int) -> bool:
    start = message_index
    while start > 0 and not is_user_turn_boundary(messages[start]):
        start -= 1
    if not is_user_turn_boundary(messages[start]):
        start = 0

    end = message_index + 1
    while end < len(messages) and not is_user_turn_boundary(messages[end]):
        end += 1

    return any(message.get("role") == "assistant" and assistant_has_tool_call(message) for message in messages[start:end])


def should_replay_reasoning_content(messages: ConversationHistory, message_index: int) -> bool:
    message = messages[message_index]
    return message.get("role") == "assistant" and turn_has_tool_call(messages, message_index)


def estimate_replay_tokens(messages: ConversationHistory, message_index: int) -> int:
    message = messages[message_index]
    include_thinking = should_replay_reasoning_content(messages, message_index)
    return estimate_tokens(message, include_thinking=include_thinking)


def estimate_context_tokens(messages: ConversationHistory, token_counter: TokenCounter | None = None) -> dict[str, int | None]:
    if token_counter is not None:
        counted = token_counter(messages)
        return {"tokens": counted, "usageTokens": 0, "trailingTokens": counted, "lastUsageIndex": None}
    estimated = sum(estimate_replay_tokens(messages, index) for index in range(len(messages)))
    return {"tokens": estimated, "usageTokens": 0, "trailingTokens": estimated, "lastUsageIndex": None}


def prepare_compaction(
    entries: list[dict[str, Any]],
    settings: dict[str, Any],
    *,
    token_counter: TokenCounter | None = None,
) -> dict[str, Any] | None:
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
    tokens_before = estimate_context_tokens(build_session_context(entries), token_counter=token_counter)["tokens"]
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


def build_session_context(entries: list[dict[str, Any]]) -> ConversationHistory:
    compaction_index = next((index for index in range(len(entries) - 1, -1, -1) if entries[index].get("type") == "compaction"), None)
    if compaction_index is not None:
        compaction = entries[compaction_index]
        post_compaction_entries = entries[compaction_index + 1 :]
        return build_compacted_context(
            entries[:compaction_index] + post_compaction_entries,
            {
                "summary": compaction.get("summary", ""),
                "tokensBefore": compaction.get("tokensBefore"),
                "firstKeptEntryId": compaction.get("firstKeptEntryId"),
                "timestamp": parse_timestamp_ms(compaction.get("timestamp")),
                "details": compaction.get("details"),
            },
            post_compaction_entries=post_compaction_entries,
        )
    messages: ConversationHistory = []
    for entry in entries:
        message = get_message_from_entry(entry)
        if message:
            messages.append(message)
    return messages


def build_compacted_context(
    entries: list[dict[str, Any]],
    result: dict[str, Any],
    *,
    post_compaction_entries: list[dict[str, Any]] | None = None,
) -> ConversationHistory:
    details = result.get("details") if isinstance(result.get("details"), dict) else {}
    replacement_messages = details.get("replacementMessages")
    if isinstance(replacement_messages, list):
        messages = [copy.deepcopy(message) for message in replacement_messages if isinstance(message, dict)]
        for entry in post_compaction_entries or []:
            message = get_message_from_entry(entry)
            if message:
                messages.append(message)
        return messages

    summary_message: dict[str, Any] = {
        "role": "compactionSummary",
        "summary": result.get("summary", ""),
        "tokensBefore": result.get("tokensBefore"),
        "timestamp": result.get("timestamp") or now_ms(),
    }
    summary_format = result.get("summaryFormat") or details.get("summaryFormat")
    if summary_format:
        summary_message["summaryFormat"] = summary_format
    messages: ConversationHistory = [summary_message]
    found_first_kept = False
    for entry in entries:
        if entry.get("id") == result.get("firstKeptEntryId"):
            found_first_kept = True
        if found_first_kept:
            message = get_message_from_entry(entry)
            if message:
                messages.append(message)
    return messages


def get_message_from_entry(entry: dict[str, Any]) -> dict[str, Any] | None:
    if entry.get("type") == "message":
        return entry.get("message")
    if entry.get("type") == "compaction":
        message: dict[str, Any] = {
            "role": "compactionSummary",
            "summary": entry.get("summary", ""),
            "tokensBefore": entry.get("tokensBefore"),
            "timestamp": parse_timestamp_ms(entry.get("timestamp")),
        }
        details = entry.get("details")
        if isinstance(details, dict) and details.get("summaryFormat"):
            message["summaryFormat"] = details["summaryFormat"]
        return message
    return None


def get_message_from_entry_for_compaction(entry: dict[str, Any]) -> dict[str, Any] | None:
    if entry.get("type") == "compaction":
        return None
    return get_message_from_entry(entry)


def extract_file_operations(messages: ConversationHistory, entries: list[dict[str, Any]], prev_compaction_index: int) -> dict[str, set[str]]:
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
        if not isinstance(args, dict):
            continue
        kind = block.get("toolKind") or block.get("name")
        if kind == "read":
            add_path(file_ops["read"], args.get("path"))
        elif kind == "write":
            add_path(file_ops["written"], args.get("path"))
        elif kind == "edit":
            add_path(file_ops["edited"], args.get("path"))
        elif kind == "replace":
            target = file_ops["written"] if args.get("old_string") == "" else file_ops["edited"]
            add_path(target, args.get("file_path"))
        elif kind == "apply_patch":
            for action, path in extract_patch_paths(args.get("patch")):
                target = file_ops["written"] if action == "add" else file_ops["edited"]
                add_path(target, path)


def add_path(paths: set[str], path: Any) -> None:
    if isinstance(path, str) and path:
        paths.add(path)


def extract_patch_paths(patch: Any) -> list[tuple[str, str]]:
    if not isinstance(patch, str):
        return []
    paths: list[tuple[str, str]] = []
    for line in patch.splitlines():
        if line.startswith("*** Add File: "):
            paths.append(("add", line.removeprefix("*** Add File: ")))
        elif line.startswith("*** Update File: "):
            paths.append(("update", line.removeprefix("*** Update File: ")))
        elif line.startswith("*** Delete File: "):
            paths.append(("delete", line.removeprefix("*** Delete File: ")))
    return paths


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


def compact_prepared(preparation: dict[str, Any], chat_assistant: ChatAssistant) -> dict[str, Any]:
    first_kept_entry_id = preparation["firstKeptEntryId"]
    tokens_before = preparation["tokensBefore"]
    messages_to_summarize = preparation["messagesToSummarize"]
    turn_prefix_messages = preparation["turnPrefixMessages"]
    previous_summary = preparation.get("previousSummary")
    reserve_tokens = int(preparation["settings"]["reserveTokens"])
    if preparation["isSplitTurn"] and turn_prefix_messages:
        history = generate_summary(messages_to_summarize, reserve_tokens, previous_summary, chat_assistant) if messages_to_summarize else "No prior history."
        turn_prefix = generate_turn_prefix_summary(turn_prefix_messages, reserve_tokens, chat_assistant)
        summary = f"{history}\n\n---\n\n**Turn Context (split turn):**\n\n{turn_prefix}"
    else:
        summary = generate_summary(messages_to_summarize, reserve_tokens, previous_summary, chat_assistant)
    read_files, modified_files = compute_file_lists(preparation["fileOps"])
    summary += format_file_operations(read_files, modified_files)
    return {
        "summary": summary,
        "firstKeptEntryId": first_kept_entry_id,
        "tokensBefore": tokens_before,
        "details": {"readFiles": read_files, "modifiedFiles": modified_files},
    }


def generate_summary(
    current_messages: ConversationHistory,
    reserve_tokens: int,
    previous_summary: str | None,
    chat_assistant: ChatAssistant,
) -> str:
    base_prompt = UPDATE_SUMMARIZATION_PROMPT if previous_summary else SUMMARIZATION_PROMPT
    conversation_text = serialize_conversation(convert_to_llm(current_messages))
    prompt_text = f"<conversation>\n{conversation_text}\n</conversation>\n\n"
    if previous_summary:
        prompt_text += f"<previous-summary>\n{previous_summary}\n</previous-summary>\n\n"
    prompt_text += base_prompt
    messages = [{"role": "user", "content": [{"type": "text", "text": prompt_text}], "timestamp": now_ms()}]
    assistant = chat_assistant(messages, SUMMARIZATION_SYSTEM_PROMPT, math.floor(0.8 * reserve_tokens))
    if assistant.get("stopReason") == "error":
        raise RuntimeError(f"Summarization failed: {assistant.get('errorMessage') or 'Unknown error'}")
    return "\n".join(block.get("text", "") for block in assistant.get("content", []) if block.get("type") == "text")


def generate_turn_prefix_summary(messages: ConversationHistory, reserve_tokens: int, chat_assistant: ChatAssistant) -> str:
    conversation_text = serialize_conversation(convert_to_llm(messages))
    prompt_text = f"<conversation>\n{conversation_text}\n</conversation>\n\n{TURN_PREFIX_SUMMARIZATION_PROMPT}"
    summary_messages = [{"role": "user", "content": [{"type": "text", "text": prompt_text}], "timestamp": now_ms()}]
    assistant = chat_assistant(summary_messages, SUMMARIZATION_SYSTEM_PROMPT, math.floor(0.5 * reserve_tokens))
    if assistant.get("stopReason") == "error":
        raise RuntimeError(f"Turn prefix summarization failed: {assistant.get('errorMessage') or 'Unknown error'}")
    return "\n".join(block.get("text", "") for block in assistant.get("content", []) if block.get("type") == "text")


def convert_to_llm(messages: ConversationHistory) -> ConversationHistory:
    result = []
    for message in messages:
        role = message.get("role")
        if role == "compactionSummary":
            result.append(
                {
                    "role": "user",
                    "content": [{"type": "text", "text": compaction_summary_message_content(message)}],
                    "timestamp": message.get("timestamp"),
                }
            )
        elif role in {"user", "assistant", "toolResult"}:
            result.append(message)
    return result


def serialize_conversation(messages: ConversationHistory) -> str:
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


def tool_result_text_content(message: dict[str, Any]) -> str:
    content = message.get("content") or []
    return "\n".join(block.get("text", "") for block in content if block.get("type") == "text")
