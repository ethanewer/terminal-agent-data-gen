from __future__ import annotations

import copy
import math
from typing import Any

from ..tools import now_ms
from .default import ConversationHistory, estimate_tokens, tool_result_text_content


def assistant_text(assistant: dict[str, Any]) -> str:
    return "\n".join(block.get("text", "") for block in assistant.get("content", []) if block.get("type") == "text").strip()


def make_user_message(text: str) -> dict[str, Any]:
    return {"role": "user", "content": [{"type": "text", "text": text}], "timestamp": now_ms()}


def make_assistant_text_message(text: str) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": [{"type": "text", "text": text}],
        "stopReason": "stop",
        "timestamp": now_ms(),
    }


def make_compaction_summary(summary: str, tokens_before: int | None = None, summary_format: str | None = None) -> dict[str, Any]:
    message: dict[str, Any] = {
        "role": "compactionSummary",
        "summary": summary,
        "tokensBefore": tokens_before,
        "timestamp": now_ms(),
    }
    if summary_format:
        message["summaryFormat"] = summary_format
    return message


def first_entry_id_for_messages(entries: list[dict[str, Any]], messages: ConversationHistory) -> str | None:
    for message in messages:
        for entry in entries:
            if entry.get("type") != "message":
                continue
            entry_message = entry.get("message")
            if entry_message is message or entry_message == message:
                entry_id = entry.get("id")
                if isinstance(entry_id, str):
                    return entry_id
    for entry in entries:
        entry_id = entry.get("id")
        if isinstance(entry_id, str):
            return entry_id
    return None


def compact_result(
    summary: str,
    first_kept_entry_id: str,
    tokens_before: int,
    *,
    compactor: str,
    summary_format: str | None = None,
    extra_details: dict[str, Any] | None = None,
    replacement_messages: ConversationHistory | None = None,
) -> dict[str, Any]:
    details = {"compactor": compactor}
    if summary_format:
        details["summaryFormat"] = summary_format
    if extra_details:
        details.update(extra_details)
    if replacement_messages is not None:
        details["replacementMessages"] = copy.deepcopy(replacement_messages)
    result: dict[str, Any] = {
        "summary": summary,
        "firstKeptEntryId": first_kept_entry_id,
        "tokensBefore": tokens_before,
        "details": details,
    }
    if summary_format:
        result["summaryFormat"] = summary_format
    return result


def max_summary_tokens(settings: dict[str, Any], fraction: float = 0.8, fallback: int = 2048) -> int:
    reserve = int(settings.get("reserveTokens") or 0)
    max_output = int(settings.get("maxOutputTokens") or 0)
    limit = math.floor(reserve * fraction) if reserve > 0 else fallback
    if max_output > 0:
        return max(1, min(limit, max_output))
    return max(256, limit)


def user_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(block.get("text", "") for block in content if block.get("type") == "text")
    return ""


def copy_messages_with_truncated_tool_results(messages: ConversationHistory, max_chars: int) -> ConversationHistory:
    result: ConversationHistory = []
    for message in messages:
        if message.get("role") != "toolResult":
            result.append(copy.deepcopy(message))
            continue
        text = tool_result_text_content(message)
        if len(text) > max_chars:
            text = f"{text[:max_chars]}\n\n[... {len(text) - max_chars} more characters truncated]"
        copied = copy.deepcopy(message)
        copied["content"] = [{"type": "text", "text": text}]
        result.append(copied)
    return result


def recent_turn_start_indices(messages: ConversationHistory) -> list[int]:
    return [index for index, message in enumerate(messages) if message.get("role") == "user"]


def split_tail_by_turn_budget(messages: ConversationHistory, tail_turns: int, budget_tokens: int) -> tuple[ConversationHistory, ConversationHistory]:
    if tail_turns <= 0:
        return messages, []
    starts = recent_turn_start_indices(messages)
    if not starts:
        return messages, []
    recent_starts = starts[-tail_turns:]
    candidates: list[tuple[int, int]] = []
    for position, start in enumerate(recent_starts):
        try:
            next_start = starts[starts.index(start) + 1]
        except IndexError:
            next_start = len(messages)
        candidates.append((start, next_start))

    total = 0
    keep_start: int | None = None
    for start, end in reversed(candidates):
        turn_tokens = sum(estimate_tokens(message) for message in messages[start:end])
        if total + turn_tokens <= budget_tokens:
            total += turn_tokens
            keep_start = start
            continue
        remaining = budget_tokens - total
        if remaining > 0 and end - start > 1:
            for split_start in range(start + 1, end):
                if messages[split_start].get("role") == "toolResult":
                    continue
                split_tokens = sum(estimate_tokens(message) for message in messages[split_start:end])
                if split_tokens <= remaining:
                    keep_start = split_start
                    break
        break

    if keep_start is None or keep_start <= 0:
        return messages, []
    return messages[:keep_start], messages[keep_start:]
