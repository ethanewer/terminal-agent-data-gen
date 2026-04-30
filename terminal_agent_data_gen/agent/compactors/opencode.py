from __future__ import annotations

from typing import Any

from ._shared import (
    assistant_text,
    compact_result,
    copy_messages_with_truncated_tool_results,
    first_entry_id_for_messages,
    make_compaction_summary,
    make_user_message,
    max_summary_tokens,
    split_tail_by_turn_budget,
)
from .default import ChatAssistant, CompactionContext, ConversationHistory, convert_to_llm, estimate_context_tokens


COMPACTION_SYSTEM_PROMPT = """You are an anchored context summarization assistant for coding sessions.

Summarize only the conversation history you are given. The newest turns may be kept verbatim outside your summary, so focus on the older context that still matters for continuing the work.

If the prompt includes a <previous-summary> block, treat it as the current anchored summary. Update it with the new history by preserving still-true details, removing stale details, and merging in new facts.

Always follow the exact output structure requested by the user prompt. Keep every section, preserve exact file paths and identifiers when known, and prefer terse bullets over paragraphs.

Do not answer the conversation itself. Do not mention that you are summarizing, compacting, or merging context. Respond in the same language as the conversation."""

SUMMARY_TEMPLATE = """Output exactly the Markdown structure shown inside <template> and keep the section order unchanged. Do not include the <template> tags in your response.
<template>
## Goal
- [single-sentence task summary]

## Constraints & Preferences
- [user constraints, preferences, specs, or "(none)"]

## Progress
### Done
- [completed work or "(none)"]

### In Progress
- [current work or "(none)"]

### Blocked
- [blockers or "(none)"]

## Key Decisions
- [decision and why, or "(none)"]

## Next Steps
- [ordered next actions or "(none)"]

## Critical Context
- [important technical facts, errors, open questions, or "(none)"]

## Relevant Files
- [file or directory path: why it matters, or "(none)"]
</template>

Rules:
- Keep every section, even when empty.
- Use terse bullets, not prose paragraphs.
- Preserve exact file paths, commands, error strings, and identifiers when known.
- Do not mention the summary process or that context was compacted."""

DEFAULT_TAIL_TURNS = 2
MIN_PRESERVE_RECENT_TOKENS = 2_000
MAX_PRESERVE_RECENT_TOKENS = 8_000
TOOL_OUTPUT_MAX_CHARS = 2_000


def compact_conversation(history: ConversationHistory, context: CompactionContext) -> ConversationHistory | None:
    """opencode-style anchored summary plus preserved recent tail."""
    if history and history[-1].get("role") == "assistant":
        raise ValueError("Compaction input must not end with an assistant message.")
    if context.entries and context.entries[-1].get("type") == "compaction":
        return None

    tokens_before = int(estimate_context_tokens(history, token_counter=context.token_counter)["tokens"])
    previous_summary = last_compaction_summary(history)
    active_messages = [message for message in history if message.get("role") != "compactionSummary"]
    head, tail = split_tail_by_turn_budget(active_messages, DEFAULT_TAIL_TURNS, preserve_recent_budget(context.settings))
    summary = generate_summary(head, previous_summary, context.chat_assistant, context.settings)
    summary_message = make_compaction_summary(summary, tokens_before, "raw")
    compacted: ConversationHistory = [summary_message, *tail]
    first_kept = first_entry_id_for_messages(context.entries, tail) if tail else ""
    if tail and not first_kept:
        return None
    context.result = compact_result(
        summary,
        first_kept,
        tokens_before,
        compactor="opencode",
        summary_format="raw",
        extra_details={"tailMessages": len(tail), "tailTurns": DEFAULT_TAIL_TURNS},
        replacement_messages=compacted,
    )
    return compacted


def generate_summary(
    head: ConversationHistory,
    previous_summary: str | None,
    chat_assistant: ChatAssistant,
    settings: dict[str, Any],
) -> str:
    prompt = build_prompt(previous_summary)
    model_history = convert_to_llm(copy_messages_with_truncated_tool_results(head, TOOL_OUTPUT_MAX_CHARS))
    assistant = chat_assistant([*model_history, make_user_message(prompt)], COMPACTION_SYSTEM_PROMPT, max_summary_tokens(settings))
    if assistant.get("stopReason") == "error":
        raise RuntimeError(f"opencode summarization failed: {assistant.get('errorMessage') or 'Unknown error'}")
    return assistant_text(assistant)


def build_prompt(previous_summary: str | None) -> str:
    if previous_summary:
        anchor = "\n".join(
            [
                "Update the anchored summary below using the conversation history above.",
                "Preserve still-true details, remove stale details, and merge in the new facts.",
                "<previous-summary>",
                previous_summary,
                "</previous-summary>",
            ]
        )
    else:
        anchor = "Create a new anchored summary from the conversation history above."
    return f"{anchor}\n\n{SUMMARY_TEMPLATE}"


def last_compaction_summary(history: ConversationHistory) -> str | None:
    for message in reversed(history):
        if message.get("role") == "compactionSummary" and isinstance(message.get("summary"), str):
            return message["summary"]
    return None


def preserve_recent_budget(settings: dict[str, Any]) -> int:
    context_window = int(settings.get("contextWindow") or 0)
    max_output = int(settings.get("maxOutputTokens") or 0)
    if context_window <= 0:
        usable = 0
    elif max_output > 0:
        usable = max(0, context_window - max_output)
    else:
        usable = max(0, context_window - 20_000)
    return min(MAX_PRESERVE_RECENT_TOKENS, max(MIN_PRESERVE_RECENT_TOKENS, usable // 4))
