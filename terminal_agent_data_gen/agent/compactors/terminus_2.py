from __future__ import annotations

from typing import Any

from ._shared import (
    assistant_text,
    compact_result,
    first_entry_id_for_messages,
    make_assistant_text_message,
    make_user_message,
    max_summary_tokens,
)
from .default import ChatAssistant, CompactionContext, ConversationHistory, convert_to_llm, estimate_context_tokens, tool_result_text_content


def compact_conversation(history: ConversationHistory, context: CompactionContext) -> ConversationHistory | None:
    """Terminus-2-style three-subagent handoff compaction.

    Terminus-2 first summarizes prior work, asks a fresh model for missing-state
    questions from that summary, then answers those questions with access to the
    full compacted history. The main agent resumes from the original task,
    question context, model questions, and answered handoff prompt.
    """
    if history and history[-1].get("role") == "assistant":
        raise ValueError("Compaction input must not end with an assistant message.")
    if context.entries and context.entries[-1].get("type") == "compaction":
        return None
    if not history:
        return None

    tokens_before = int(estimate_context_tokens(history, token_counter=context.token_counter)["tokens"])
    original_instruction = first_user_text(history)
    current_screen = latest_tool_screen(history)

    summary_prompt = build_summary_prompt(original_instruction)
    summary = call_subagent(
        [*convert_to_llm(history), make_user_message(summary_prompt)],
        "",
        context.chat_assistant,
        context.settings,
        "Terminus-2 summary generation",
        0.45,
    )

    question_prompt = build_question_prompt(original_instruction, summary, current_screen)
    questions = call_subagent(
        [make_user_message(question_prompt)],
        "",
        context.chat_assistant,
        context.settings,
        "Terminus-2 question generation",
        0.35,
    )

    answer_request_prompt = "The next agent has a few questions for you, please answer each of them one by one in detail:\n\n" + questions
    answer_history = [
        *convert_to_llm(history),
        make_user_message(summary_prompt),
        make_assistant_text_message(summary),
        make_user_message(answer_request_prompt),
    ]
    answers = call_subagent(
        answer_history,
        "",
        context.chat_assistant,
        context.settings,
        "Terminus-2 answer generation",
        0.45,
    )

    handoff_prompt = (
        "Here are the answers the other agent provided.\n\n"
        + answers
        + "\n\n"
        + "Continue working on this task from where the previous agent left off. "
        "You can no longer ask questions. Please follow the spec to interact with the terminal."
    )
    first_user = next((message for message in history if message.get("role") == "user"), make_user_message(original_instruction))
    compacted: ConversationHistory = [
        first_user,
        make_user_message(question_prompt),
        make_assistant_text_message(questions),
        make_user_message(handoff_prompt),
    ]
    first_kept = first_entry_id_for_messages(context.entries, [first_user]) or first_entry_id_for_messages(context.entries, history)
    if not first_kept:
        return None

    metadata_summary = format_metadata_summary(summary, questions, answers)
    context.result = compact_result(
        metadata_summary,
        first_kept,
        tokens_before,
        compactor="terminus_2",
        extra_details={"handoffMessages": len(compacted), "questionCountApprox": questions.count("?")},
        replacement_messages=compacted,
    )
    return compacted


def call_subagent(
    messages: ConversationHistory,
    system_prompt: str,
    chat_assistant: ChatAssistant,
    settings: dict[str, Any],
    label: str,
    token_fraction: float,
) -> str:
    assistant = chat_assistant(messages, system_prompt, max_summary_tokens(settings, token_fraction))
    if assistant.get("stopReason") == "error":
        raise RuntimeError(f"{label} failed: {assistant.get('errorMessage') or 'Unknown error'}")
    return assistant_text(assistant)


def build_summary_prompt(original_instruction: str) -> str:
    return f"""You are about to hand off your work to another AI agent.
            Please provide a comprehensive summary of what you have
            accomplished so far on this task:

Original Task: {original_instruction}

Based on the conversation history, please provide a detailed summary covering:
1. **Major Actions Completed** - List each significant command you executed
            and what you learned from it.
2. **Important Information Learned** - A summary of crucial findings, file
            locations, configurations, error messages, or system state discovered.
3. **Challenging Problems Addressed** - Any significant issues you
            encountered and how you resolved them.
4. **Current Status** - Exactly where you are in the task completion process.


Be comprehensive and detailed. The next agent needs to understand everything
            that has happened so far in order to continue."""


def build_question_prompt(original_instruction: str, summary: str, current_screen: str) -> str:
    return f"""You are picking up work from a previous AI agent on this task:

**Original Task:** {original_instruction}

**Summary from Previous Agent:**
{summary}

**Current Terminal Screen:**
{current_screen}

Please begin by asking several questions (at least five, more if necessary)
about the current state of the solution that are not answered in the summary
from the prior agent. After you ask these questions you will be on your own,
so ask everything you need to know."""


def first_user_text(history: ConversationHistory) -> str:
    for message in history:
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "\n".join(block.get("text", "") for block in content if block.get("type") == "text")
    return ""


def latest_tool_screen(history: ConversationHistory) -> str:
    for message in reversed(history):
        if message.get("role") != "toolResult":
            continue
        text = tool_result_text_content(message)
        return text[-4000:] if len(text) > 4000 else text
    return ""


def format_metadata_summary(summary: str, questions: str, answers: str) -> str:
    return "\n\n".join(
        [
            "## Summary from Previous Agent",
            summary or "(none)",
            "## Questions Asked",
            questions or "(none)",
            "## Answers",
            answers or "(none)",
        ]
    )
