from __future__ import annotations

from typing import Any

from ._shared import (
    assistant_text,
    compact_result,
    first_entry_id_for_messages,
    make_compaction_summary,
    make_user_message,
    max_summary_tokens,
    split_tail_by_turn_budget,
    user_text,
)
from .default import (
    ChatAssistant,
    CompactionContext,
    ConversationHistory,
    convert_to_llm,
    estimate_context_tokens,
    estimate_tokens,
)


SUMMARIZATION_PROMPT = """You are performing a CONTEXT CHECKPOINT COMPACTION. Create a handoff summary for another LLM that will resume the task.

Include:
- Current progress and key decisions made
- Important context, constraints, or user preferences
- What remains to be done (clear next steps)
- Any critical data, examples, or references needed to continue

Be concise, structured, and focused on helping the next LLM seamlessly continue the work."""

SUMMARY_PREFIX = "Another language model started to solve this problem and produced a summary of its thinking process. You also have access to the state of the tools that were used by that language model. Use this to build on the work that has already been done and avoid duplicating work. Here is the summary produced by the other language model, use the information in this summary to assist with your own analysis:"

COMPACT_USER_MESSAGE_MAX_TOKENS = 20_000
COMPAT_TAIL_TURNS = 1


def compact_conversation(history: ConversationHistory, context: CompactionContext) -> ConversationHistory | None:
    """Codex-style replacement history.

    Codex summarizes the active conversation, keeps recent user messages up to a
    fixed token budget, then appends the prefixed summary as the final user-like
    item in the replacement history.
    """
    if history and history[-1].get("role") == "assistant":
        raise ValueError("Compaction input must not end with an assistant message.")
    if context.entries and context.entries[-1].get("type") == "compaction":
        return None

    tokens_before = int(estimate_context_tokens(history, token_counter=context.token_counter)["tokens"])
    summary_suffix = generate_summary(history, context.chat_assistant, context.settings)
    summary = f"{SUMMARY_PREFIX}\n{summary_suffix or '(no summary available)'}"
    active_messages = [message for message in history if message.get("role") != "compactionSummary"]
    head, tail = split_tail_by_turn_budget(active_messages, COMPAT_TAIL_TURNS, int(context.settings.get("keepRecentTokens") or 0))
    selected_users = select_user_messages(head)
    summary_message = make_compaction_summary(summary, tokens_before, "raw")
    compacted: ConversationHistory = [*selected_users, summary_message, *tail]
    first_kept = first_entry_id_for_messages(context.entries, tail or selected_users) or first_entry_id_for_messages(context.entries, history)
    if not first_kept:
        return None
    context.result = compact_result(
        summary,
        first_kept,
        tokens_before,
        compactor="codex",
        summary_format="raw",
        extra_details={"retainedUserMessages": len(selected_users), "tailMessages": len(tail)},
        replacement_messages=compacted,
    )
    return compacted


def generate_summary(history: ConversationHistory, chat_assistant: ChatAssistant, settings: dict[str, Any]) -> str:
    messages = convert_to_llm(history)
    messages = [*messages, make_user_message(SUMMARIZATION_PROMPT)]
    assistant = chat_assistant(messages, "", max_summary_tokens(settings))
    if assistant.get("stopReason") == "error":
        raise RuntimeError(f"Codex summarization failed: {assistant.get('errorMessage') or 'Unknown error'}")
    return assistant_text(assistant)


def select_user_messages(history: ConversationHistory) -> ConversationHistory:
    selected: ConversationHistory = []
    remaining = COMPACT_USER_MESSAGE_MAX_TOKENS
    for message in reversed(history):
        if message.get("role") != "user":
            continue
        text = user_text(message)
        if not text:
            continue
        tokens = estimate_tokens(message)
        if tokens <= remaining:
            selected.append(message)
            remaining -= tokens
            continue
        if remaining > 0:
            selected.append(make_user_message(truncate_text_by_tokens(text, remaining)))
        break
    selected.reverse()
    return selected


def truncate_text_by_tokens(text: str, token_budget: int) -> str:
    char_budget = max(0, token_budget * 4)
    if len(text) <= char_budget:
        return text
    return text[-char_budget:]
