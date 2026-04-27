from __future__ import annotations

import argparse
import base64
import concurrent.futures
import fnmatch
import json
import math
import mimetypes
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import httpx

from terminal_agent_data_gen.config import AppConfig
from terminal_agent_data_gen.dataset import TaskSpec
from terminal_agent_data_gen.util import monotonic_ms, utc_now, write_json

from .base import HarnessResult


PI_COMPAT_VERSION = "0.70.2"
CURRENT_SESSION_VERSION = 3
CONFIG_DIR_NAME = ".pi"

DEFAULT_MAX_LINES = 2000
DEFAULT_MAX_BYTES = 50 * 1024
GREP_MAX_LINE_LENGTH = 500
GREP_DEFAULT_LIMIT = 100
FIND_DEFAULT_LIMIT = 1000
LS_DEFAULT_LIMIT = 500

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


class PiHarness:
    def metadata(self) -> dict[str, Any]:
        return {
            "implementation": "pi-python-compat",
            "pi_compat_version": PI_COMPAT_VERSION,
            "api": "openai-completions",
            "transport": "non-streaming",
            "notes": (
                "Self-contained Python reimplementation of the default Pi coding-agent harness. "
                "It preserves Pi's model-facing system prompt, built-in tool schemas, tool result "
                "message format, DeepSeek V4 compatibility fields, and compaction prompts without "
                "depending on the npm package."
            ),
        }

    def rollout_metadata(self, task: TaskSpec, config: AppConfig, rollout_dir: Path) -> dict[str, Any]:
        pi_agent_dir = rollout_dir / "pi-agent"
        pi_agent_dir.mkdir(parents=True, exist_ok=True)
        tools = build_tool_definitions(task.workspace_dir, config)
        system_prompt = build_pi_system_prompt(task, config, pi_agent_dir)
        return {
            "system_prompt_resolved": system_prompt,
            "tools_resolved": [tool.api_definition() for tool in tools],
            "tool_names_resolved": [tool.name for tool in tools],
            "allowed_tools_effective": select_tool_names(config),
        }

    def run(self, task: TaskSpec, config: AppConfig, recorder_base_url: str, rollout_dir: Path) -> HarnessResult:
        agent = config.agent
        pi_agent_dir = rollout_dir / "pi-agent"
        session_dir = rollout_dir / "pi-sessions"
        pi_agent_dir.mkdir(parents=True, exist_ok=True)
        session_dir.mkdir(parents=True, exist_ok=True)
        self._write_models_json(config, recorder_base_url, pi_agent_dir)

        input_path = rollout_dir / "pi-python-input.json"
        write_json(
            input_path,
            {
                "config": config.to_dict(),
                "task": _task_to_payload(task),
                "recorder_base_url": recorder_base_url,
                "pi_agent_dir": str(pi_agent_dir),
                "session_dir": str(session_dir),
            },
        )

        stdout_path = rollout_dir / "pi-events.jsonl"
        stderr_path = rollout_dir / "pi-stderr.txt"
        command = self._build_command(input_path)
        env = os.environ.copy()
        repo_root = str(Path(__file__).resolve().parents[2])
        env["PYTHONPATH"] = repo_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["PI_CODING_AGENT_DIR"] = str(pi_agent_dir)
        env["PI_TELEMETRY"] = "0"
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
                name="pi-python-stdout-capture",
                daemon=True,
            )
            stderr_thread = threading.Thread(
                target=_capture_stream,
                args=(process.stderr, stderr_path, agent.output_capture_max_bytes, stderr_stats),
                name="pi-python-stderr-capture",
                daemon=True,
            )
            stdout_thread.start()
            stderr_thread.start()
            try:
                exit_code = process.wait(timeout=agent.timeout_seconds)
            except subprocess.TimeoutExpired:
                _terminate_process_group(process, signal.SIGTERM)
                try:
                    exit_code = process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    _terminate_process_group(process, signal.SIGKILL)
                    exit_code = process.wait(timeout=30)
                    error = f"Pi Python harness timed out after {agent.timeout_seconds} seconds and required SIGKILL"
                else:
                    error = f"Pi Python harness timed out after {agent.timeout_seconds} seconds"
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
            error = f"Pi Python harness exited with code {exit_code}"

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
                "pi_agent_dir": str(pi_agent_dir),
                "models_json": str(pi_agent_dir / "models.json"),
                "child_input": str(input_path),
                "stdout_capture": stdout_stats,
                "stderr_capture": stderr_stats,
            },
        )

    def _write_models_json(self, config: AppConfig, recorder_base_url: str, pi_agent_dir: Path) -> None:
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
        write_json(pi_agent_dir / "models.json", models_json)

    def _build_command(self, input_path: Path) -> list[str]:
        return [sys.executable, "-m", "terminal_agent_data_gen.harnesses.pi", "--child", str(input_path)]


def pi_package_available() -> bool:
    return True


def select_tool_names(config: AppConfig) -> list[str]:
    return config.agent.allowed_tools if config.agent.allowed_tools is not None else ["read", "bash", "edit", "write"]


def build_tool_definitions(cwd: Path, config: AppConfig) -> list["ToolDefinition"]:
    all_tools = create_all_tools(cwd)
    return [all_tools[name] for name in select_tool_names(config) if name in all_tools]


def build_pi_system_prompt(task: TaskSpec, config: AppConfig, pi_agent_dir: Path) -> str:
    agent = config.agent
    selected_tools = select_tool_names(config)
    all_tools = create_all_tools(task.workspace_dir)
    tool_snippets: dict[str, str] = {}
    prompt_guidelines: list[str] = []
    for name in selected_tools:
        tool = all_tools.get(name)
        if not tool:
            continue
        if tool.prompt_snippet:
            tool_snippets[name] = tool.prompt_snippet
        prompt_guidelines.extend(tool.prompt_guidelines)

    loader_system_prompt = resolve_prompt_input(agent.system_prompt, task.workspace_dir)
    append_values = [resolve_prompt_input(value, task.workspace_dir) for value in agent.append_system_prompt]
    append_system_prompt = "\n\n".join(value for value in append_values if value is not None) or None
    context_files = load_project_context_files(task.workspace_dir, pi_agent_dir) if agent.context_files else []
    skills = load_explicit_skills(agent.skills, task.workspace_dir) if agent.skill_discovery or agent.skills else []
    return build_system_prompt(
        cwd=task.workspace_dir,
        selected_tools=selected_tools,
        tool_snippets=tool_snippets,
        prompt_guidelines=prompt_guidelines,
        custom_prompt=loader_system_prompt,
        append_system_prompt=append_system_prompt,
        context_files=context_files,
        skills=skills,
    )


@dataclass
class ToolDefinition:
    name: str
    label: str
    description: str
    parameters: dict[str, Any]
    execute: Callable[[dict[str, Any]], dict[str, Any]]
    prompt_snippet: str | None = None
    prompt_guidelines: list[str] = field(default_factory=list)
    prepare_arguments: Callable[[dict[str, Any]], dict[str, Any]] | None = None

    def api_definition(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
                "strict": False,
            },
        }


class PythonPiAgent:
    def __init__(
        self,
        task: TaskSpec,
        config: AppConfig,
        recorder_base_url: str,
        pi_agent_dir: Path,
        session_dir: Path,
    ):
        self.task = task
        self.config = config
        self.recorder_base_url = recorder_base_url.rstrip("/")
        self.pi_agent_dir = pi_agent_dir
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
        return build_tool_definitions(self.task.workspace_dir, self.config)

    def _build_system_prompt(self) -> str:
        if self.config.agent.extensions:
            print(
                "Warning: Python Pi harness does not execute JavaScript extension files; "
                "extension paths are preserved in metadata but ignored by this default harness.",
                file=sys.stderr,
            )
        return build_pi_system_prompt(self.task, self.config, self.pi_agent_dir)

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
        token_limit = max_tokens if max_tokens is not None else default_pi_max_tokens(self.config.model.max_tokens)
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


def create_all_tools(cwd: Path) -> dict[str, ToolDefinition]:
    return {
        "read": create_read_tool(cwd),
        "bash": create_bash_tool(cwd),
        "edit": create_edit_tool(cwd),
        "write": create_write_tool(cwd),
        "grep": create_grep_tool(cwd),
        "find": create_find_tool(cwd),
        "ls": create_ls_tool(cwd),
    }


def create_read_tool(cwd: Path) -> ToolDefinition:
    schema = {
        "type": "object",
        "required": ["path"],
        "properties": {
            "path": {"type": "string", "description": "Path to the file to read (relative or absolute)"},
            "offset": {"type": "number", "description": "Line number to start reading from (1-indexed)"},
            "limit": {"type": "number", "description": "Maximum number of lines to read"},
        },
    }

    def execute(args: dict[str, Any]) -> dict[str, Any]:
        path = args["path"]
        offset = args.get("offset")
        limit = args.get("limit")
        absolute_path = resolve_read_path(str(path), cwd)
        if not absolute_path.exists():
            raise FileNotFoundError(f"[Errno 2] No such file or directory: '{absolute_path}'")
        if absolute_path.is_dir():
            raise IsADirectoryError(f"[Errno 21] Is a directory: '{absolute_path}'")
        mime = detect_supported_image_mime_type(absolute_path)
        if mime:
            data = base64.b64encode(absolute_path.read_bytes()).decode("ascii")
            text = f"Read image file [{mime}]\n[Current model does not support images. The image will be omitted from this request.]"
            return {"content": [{"type": "text", "text": text}, {"type": "image", "data": data, "mimeType": mime}], "details": None}
        text_content = absolute_path.read_bytes().decode("utf-8", errors="replace")
        all_lines = text_content.split("\n")
        start_line = max(0, int(offset) - 1) if offset is not None else 0
        start_line_display = start_line + 1
        if start_line >= len(all_lines):
            raise ValueError(f"Offset {offset} is beyond end of file ({len(all_lines)} lines total)")
        user_limited_lines = None
        if limit is not None:
            end_line = min(start_line + int(limit), len(all_lines))
            selected_content = "\n".join(all_lines[start_line:end_line])
            user_limited_lines = end_line - start_line
        else:
            selected_content = "\n".join(all_lines[start_line:])
        truncation = truncate_head(selected_content)
        details = None
        if truncation["firstLineExceedsLimit"]:
            first_line_size = format_size(byte_len(all_lines[start_line]))
            output_text = (
                f"[Line {start_line_display} is {first_line_size}, exceeds {format_size(DEFAULT_MAX_BYTES)} limit. "
                f"Use bash: sed -n '{start_line_display}p' {path} | head -c {DEFAULT_MAX_BYTES}]"
            )
            details = {"truncation": truncation}
        elif truncation["truncated"]:
            end_line_display = start_line_display + truncation["outputLines"] - 1
            next_offset = end_line_display + 1
            output_text = truncation["content"]
            if truncation["truncatedBy"] == "lines":
                output_text += f"\n\n[Showing lines {start_line_display}-{end_line_display} of {len(all_lines)}. Use offset={next_offset} to continue.]"
            else:
                output_text += (
                    f"\n\n[Showing lines {start_line_display}-{end_line_display} of {len(all_lines)} "
                    f"({format_size(DEFAULT_MAX_BYTES)} limit). Use offset={next_offset} to continue.]"
                )
            details = {"truncation": truncation}
        elif user_limited_lines is not None and start_line + user_limited_lines < len(all_lines):
            remaining = len(all_lines) - (start_line + user_limited_lines)
            next_offset = start_line + user_limited_lines + 1
            output_text = f"{truncation['content']}\n\n[{remaining} more lines in file. Use offset={next_offset} to continue.]"
        else:
            output_text = truncation["content"]
        return {"content": [{"type": "text", "text": output_text}], "details": details}

    return ToolDefinition(
        name="read",
        label="read",
        description=(
            "Read the contents of a file. Supports text files and images (jpg, png, gif, webp). "
            "Images are sent as attachments. For text files, output is truncated to 2000 lines or "
            "50KB (whichever is hit first). Use offset/limit for large files. When you need the "
            "full file, continue with offset until complete."
        ),
        prompt_snippet="Read file contents",
        prompt_guidelines=["Use read to examine files instead of cat or sed."],
        parameters=schema,
        execute=execute,
    )


def create_bash_tool(cwd: Path) -> ToolDefinition:
    schema = {
        "type": "object",
        "required": ["command"],
        "properties": {
            "command": {"type": "string", "description": "Bash command to execute"},
            "timeout": {"type": "number", "description": "Timeout in seconds (optional, no default timeout)"},
        },
    }

    def execute(args: dict[str, Any]) -> dict[str, Any]:
        command = args["command"]
        timeout = args.get("timeout")
        if not cwd.exists():
            raise RuntimeError(f"Working directory does not exist: {cwd}\nCannot execute bash commands.")
        shell = "/bin/bash" if Path("/bin/bash").exists() else (shutil.which("bash") or "sh")
        process = subprocess.Popen(
            [shell, "-c", command],
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            env=os.environ.copy(),
        )
        try:
            output_bytes, _ = process.communicate(timeout=float(timeout) if timeout else None)
            timed_out = False
        except subprocess.TimeoutExpired:
            _terminate_process_group(process, signal.SIGTERM)
            try:
                output_bytes, _ = process.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                _terminate_process_group(process, signal.SIGKILL)
                output_bytes, _ = process.communicate(timeout=5)
            timed_out = True
        output = output_bytes.decode("utf-8", errors="replace")
        if timed_out:
            if output:
                output += "\n\n"
            output += f"Command timed out after {int(timeout) if timeout == int(timeout) else timeout} seconds"
            raise RuntimeError(output)
        truncation = truncate_tail(output)
        full_output_path = None
        output_text = truncation["content"] or "(no output)"
        details = None
        if truncation["truncated"]:
            full_output_path = temp_bash_output_path()
            Path(full_output_path).write_text(output, encoding="utf-8", errors="replace")
            details = {"truncation": truncation, "fullOutputPath": full_output_path}
            start_line = truncation["totalLines"] - truncation["outputLines"] + 1
            end_line = truncation["totalLines"]
            if truncation["lastLinePartial"]:
                last_line_size = format_size(byte_len(output.split("\n")[-1] if output else ""))
                output_text += (
                    f"\n\n[Showing last {format_size(truncation['outputBytes'])} of line {end_line} "
                    f"(line is {last_line_size}). Full output: {full_output_path}]"
                )
            elif truncation["truncatedBy"] == "lines":
                output_text += f"\n\n[Showing lines {start_line}-{end_line} of {truncation['totalLines']}. Full output: {full_output_path}]"
            else:
                output_text += (
                    f"\n\n[Showing lines {start_line}-{end_line} of {truncation['totalLines']} "
                    f"({format_size(DEFAULT_MAX_BYTES)} limit). Full output: {full_output_path}]"
                )
        if process.returncode not in (0, None):
            output_text += f"\n\nCommand exited with code {process.returncode}"
            raise RuntimeError(output_text)
        return {"content": [{"type": "text", "text": output_text}], "details": details}

    return ToolDefinition(
        name="bash",
        label="bash",
        description=(
            "Execute a bash command in the current working directory. Returns stdout and stderr. "
            "Output is truncated to last 2000 lines or 50KB (whichever is hit first). If truncated, "
            "full output is saved to a temp file. Optionally provide a timeout in seconds."
        ),
        prompt_snippet="Execute bash commands (ls, grep, find, etc.)",
        parameters=schema,
        execute=execute,
    )


def create_edit_tool(cwd: Path) -> ToolDefinition:
    schema = {
        "type": "object",
        "required": ["path", "edits"],
        "properties": {
            "path": {"type": "string", "description": "Path to the file to edit (relative or absolute)"},
            "edits": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["oldText", "newText"],
                    "properties": {
                        "oldText": {
                            "type": "string",
                            "description": (
                                "Exact text for one targeted replacement. It must be unique in the original file "
                                "and must not overlap with any other edits[].oldText in the same call."
                            ),
                        },
                        "newText": {"type": "string", "description": "Replacement text for this targeted edit."},
                    },
                    "additionalProperties": False,
                },
                "description": (
                    "One or more targeted replacements. Each edit is matched against the original file, not "
                    "incrementally. Do not include overlapping or nested edits. If two changes touch the same "
                    "block or nearby lines, merge them into one edit instead."
                ),
            },
        },
        "additionalProperties": False,
    }

    def execute(args: dict[str, Any]) -> dict[str, Any]:
        path = args["path"]
        edits = args["edits"]
        if not isinstance(edits, list) or not edits:
            raise ValueError("Edit tool input is invalid. edits must contain at least one replacement.")
        absolute_path = resolve_to_cwd(path, cwd)
        if not absolute_path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        raw_content = absolute_path.read_text(encoding="utf-8", errors="replace")
        bom, content = strip_bom(raw_content)
        original_ending = detect_line_ending(content)
        normalized_content = normalize_to_lf(content)
        base_content, new_content = apply_edits_to_normalized_content(normalized_content, edits, path)
        absolute_path.write_text(bom + restore_line_endings(new_content, original_ending), encoding="utf-8")
        diff_result = generate_diff_string(base_content, new_content)
        return {
            "content": [{"type": "text", "text": f"Successfully replaced {len(edits)} block(s) in {path}."}],
            "details": diff_result,
        }

    return ToolDefinition(
        name="edit",
        label="edit",
        description=(
            "Edit a single file using exact text replacement. Every edits[].oldText must match a unique, "
            "non-overlapping region of the original file. If two changes affect the same block or nearby "
            "lines, merge them into one edit instead of emitting overlapping edits. Do not include large "
            "unchanged regions just to connect distant changes."
        ),
        prompt_snippet="Make precise file edits with exact text replacement, including multiple disjoint edits in one call",
        prompt_guidelines=[
            "Use edit for precise changes (edits[].oldText must match exactly)",
            "When changing multiple separate locations in one file, use one edit call with multiple entries in edits[] instead of multiple edit calls",
            "Each edits[].oldText is matched against the original file, not after earlier edits are applied. Do not emit overlapping or nested edits. Merge nearby changes into one edit.",
            "Keep edits[].oldText as small as possible while still being unique in the file. Do not pad with large unchanged regions.",
        ],
        parameters=schema,
        execute=execute,
        prepare_arguments=prepare_edit_arguments,
    )


def create_write_tool(cwd: Path) -> ToolDefinition:
    schema = {
        "type": "object",
        "required": ["path", "content"],
        "properties": {
            "path": {"type": "string", "description": "Path to the file to write (relative or absolute)"},
            "content": {"type": "string", "description": "Content to write to the file"},
        },
    }

    def execute(args: dict[str, Any]) -> dict[str, Any]:
        path = args["path"]
        content = args["content"]
        absolute_path = resolve_to_cwd(path, cwd)
        absolute_path.parent.mkdir(parents=True, exist_ok=True)
        absolute_path.write_text(content, encoding="utf-8")
        return {
            "content": [{"type": "text", "text": f"Successfully wrote {len(content)} bytes to {path}"}],
            "details": None,
        }

    return ToolDefinition(
        name="write",
        label="write",
        description="Write content to a file. Creates the file if it doesn't exist, overwrites if it does. Automatically creates parent directories.",
        prompt_snippet="Create or overwrite files",
        prompt_guidelines=["Use write only for new files or complete rewrites."],
        parameters=schema,
        execute=execute,
    )


def create_ls_tool(cwd: Path) -> ToolDefinition:
    schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Directory to list (default: current directory)"},
            "limit": {"type": "number", "description": "Maximum number of entries to return (default: 500)"},
        },
    }

    def execute(args: dict[str, Any]) -> dict[str, Any]:
        raw_path = args.get("path") or "."
        limit = int(args.get("limit") or LS_DEFAULT_LIMIT)
        dir_path = resolve_to_cwd(raw_path, cwd)
        if not dir_path.exists():
            raise FileNotFoundError(f"Path not found: {dir_path}")
        if not dir_path.is_dir():
            raise NotADirectoryError(f"Not a directory: {dir_path}")
        entries = sorted(os.listdir(dir_path), key=lambda value: value.lower())
        results = []
        entry_limit_reached = False
        for entry in entries:
            if len(results) >= limit:
                entry_limit_reached = True
                break
            full_path = dir_path / entry
            suffix = "/" if full_path.is_dir() else ""
            results.append(entry + suffix)
        if not results:
            return {"content": [{"type": "text", "text": "(empty directory)"}], "details": None}
        truncation = truncate_head("\n".join(results), {"maxLines": sys.maxsize})
        output = truncation["content"]
        details: dict[str, Any] = {}
        notices = []
        if entry_limit_reached:
            notices.append(f"{limit} entries limit reached. Use limit={limit * 2} for more")
            details["entryLimitReached"] = limit
        if truncation["truncated"]:
            notices.append(f"{format_size(DEFAULT_MAX_BYTES)} limit reached")
            details["truncation"] = truncation
        if notices:
            output += f"\n\n[{'. '.join(notices)}]"
        return {"content": [{"type": "text", "text": output}], "details": details or None}

    return ToolDefinition(
        name="ls",
        label="ls",
        description="List directory contents. Returns entries sorted alphabetically, with '/' suffix for directories. Includes dotfiles. Output is truncated to 500 entries or 50KB (whichever is hit first).",
        prompt_snippet="List directory contents",
        parameters=schema,
        execute=execute,
    )


def create_grep_tool(cwd: Path) -> ToolDefinition:
    schema = {
        "type": "object",
        "required": ["pattern"],
        "properties": {
            "pattern": {"type": "string", "description": "Search pattern (regex or literal string)"},
            "path": {"type": "string", "description": "Directory or file to search (default: current directory)"},
            "glob": {"type": "string", "description": "Filter files by glob pattern, e.g. '*.ts' or '**/*.spec.ts'"},
            "ignoreCase": {"type": "boolean", "description": "Case-insensitive search (default: false)"},
            "literal": {"type": "boolean", "description": "Treat pattern as literal string instead of regex (default: false)"},
            "context": {"type": "number", "description": "Number of lines to show before and after each match (default: 0)"},
            "limit": {"type": "number", "description": "Maximum number of matches to return (default: 100)"},
        },
    }

    def execute(args: dict[str, Any]) -> dict[str, Any]:
        rg = shutil.which("rg")
        if not rg:
            raise RuntimeError("ripgrep (rg) is not available and could not be downloaded")
        pattern = args["pattern"]
        search_path = resolve_to_cwd(args.get("path") or ".", cwd)
        if not search_path.exists():
            raise FileNotFoundError(f"Path not found: {search_path}")
        is_directory = search_path.is_dir()
        context_value = int(args.get("context") or 0)
        limit = max(1, int(args.get("limit") or GREP_DEFAULT_LIMIT))
        command = [rg, "--json", "--line-number", "--color=never", "--hidden"]
        if args.get("ignoreCase"):
            command.append("--ignore-case")
        if args.get("literal"):
            command.append("--fixed-strings")
        if args.get("glob"):
            command.extend(["--glob", args["glob"]])
        command.extend([pattern, str(search_path)])
        proc = subprocess.run(command, cwd=cwd, capture_output=True, text=True)
        if proc.returncode not in (0, 1):
            raise RuntimeError(proc.stderr.strip() or f"ripgrep exited with code {proc.returncode}")
        matches = []
        for line in proc.stdout.splitlines():
            if len(matches) >= limit:
                break
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("type") != "match":
                continue
            file_path = event.get("data", {}).get("path", {}).get("text")
            line_number = event.get("data", {}).get("line_number")
            line_text = event.get("data", {}).get("lines", {}).get("text")
            if file_path and isinstance(line_number, int):
                matches.append((Path(file_path), line_number, line_text))
        if not matches:
            return {"content": [{"type": "text", "text": "No matches found"}], "details": None}
        output_lines = []
        lines_truncated = False

        def format_path(file_path: Path) -> str:
            if is_directory:
                try:
                    return file_path.relative_to(search_path).as_posix()
                except ValueError:
                    pass
            return file_path.name

        for file_path, line_number, line_text in matches:
            if context_value == 0 and line_text is not None:
                sanitized = line_text.replace("\r\n", "\n").replace("\r", "").removesuffix("\n")
                truncated_text, was_truncated = truncate_line(sanitized)
                lines_truncated = lines_truncated or was_truncated
                output_lines.append(f"{format_path(file_path)}:{line_number}: {truncated_text}")
            else:
                try:
                    file_lines = file_path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n").split("\n")
                except Exception:
                    output_lines.append(f"{format_path(file_path)}:{line_number}: (unable to read file)")
                    continue
                start = max(1, line_number - context_value) if context_value > 0 else line_number
                end = min(len(file_lines), line_number + context_value) if context_value > 0 else line_number
                for current in range(start, end + 1):
                    sanitized = (file_lines[current - 1] if current - 1 < len(file_lines) else "").replace("\r", "")
                    truncated_text, was_truncated = truncate_line(sanitized)
                    lines_truncated = lines_truncated or was_truncated
                    sep = ":" if current == line_number else "-"
                    output_lines.append(f"{format_path(file_path)}{sep}{current}{sep} {truncated_text}")
        truncation = truncate_head("\n".join(output_lines), {"maxLines": sys.maxsize})
        output = truncation["content"]
        details: dict[str, Any] = {}
        notices = []
        if len(matches) >= limit:
            notices.append(f"{limit} matches limit reached. Use limit={limit * 2} for more, or refine pattern")
            details["matchLimitReached"] = limit
        if truncation["truncated"]:
            notices.append(f"{format_size(DEFAULT_MAX_BYTES)} limit reached")
            details["truncation"] = truncation
        if lines_truncated:
            notices.append(f"Some lines truncated to {GREP_MAX_LINE_LENGTH} chars. Use read tool to see full lines")
            details["linesTruncated"] = True
        if notices:
            output += f"\n\n[{'. '.join(notices)}]"
        return {"content": [{"type": "text", "text": output}], "details": details or None}

    return ToolDefinition(
        name="grep",
        label="grep",
        description="Search file contents for a pattern. Returns matching lines with file paths and line numbers. Respects .gitignore. Output is truncated to 100 matches or 50KB (whichever is hit first). Long lines are truncated to 500 chars.",
        prompt_snippet="Search file contents for patterns (respects .gitignore)",
        parameters=schema,
        execute=execute,
    )


def create_find_tool(cwd: Path) -> ToolDefinition:
    schema = {
        "type": "object",
        "required": ["pattern"],
        "properties": {
            "pattern": {"type": "string", "description": "Glob pattern to match files, e.g. '*.ts', '**/*.json', or 'src/**/*.spec.ts'"},
            "path": {"type": "string", "description": "Directory to search in (default: current directory)"},
            "limit": {"type": "number", "description": "Maximum number of results (default: 1000)"},
        },
    }

    def execute(args: dict[str, Any]) -> dict[str, Any]:
        pattern = args["pattern"]
        search_path = resolve_to_cwd(args.get("path") or ".", cwd)
        limit = int(args.get("limit") or FIND_DEFAULT_LIMIT)
        if not search_path.exists():
            raise FileNotFoundError(f"Path not found: {search_path}")
        fd = shutil.which("fd")
        if fd:
            command = [fd, "--glob", "--color=never", "--hidden", "--no-require-git", "--max-results", str(limit)]
            effective_pattern = pattern
            if "/" in pattern:
                command.append("--full-path")
                if not pattern.startswith("/") and not pattern.startswith("**/") and pattern != "**":
                    effective_pattern = f"**/{pattern}"
            command.extend([effective_pattern, str(search_path)])
            proc = subprocess.run(command, cwd=cwd, capture_output=True, text=True)
            if proc.returncode != 0 and not proc.stdout:
                raise RuntimeError(proc.stderr.strip() or f"fd exited with code {proc.returncode}")
            raw_lines = [line for line in proc.stdout.splitlines() if line.strip()]
        else:
            raw_lines = []
            for path in search_path.rglob("*"):
                if len(raw_lines) >= limit:
                    break
                rel = path.relative_to(search_path).as_posix()
                if fnmatch.fnmatch(rel, pattern) or fnmatch.fnmatch(path.name, pattern):
                    raw_lines.append(str(path) + ("/" if path.is_dir() else ""))
        if not raw_lines:
            return {"content": [{"type": "text", "text": "No files found matching pattern"}], "details": None}
        relativized = []
        for raw_line in raw_lines:
            line = raw_line.rstrip("\r").strip()
            if not line:
                continue
            had_trailing_slash = line.endswith("/") or line.endswith("\\")
            candidate = Path(line)
            try:
                relative_path = candidate.relative_to(search_path).as_posix()
            except ValueError:
                relative_path = os.path.relpath(line.rstrip("/\\"), search_path).replace(os.sep, "/")
            if had_trailing_slash and not relative_path.endswith("/"):
                relative_path += "/"
            relativized.append(relative_path)
        truncation = truncate_head("\n".join(relativized), {"maxLines": sys.maxsize})
        output = truncation["content"]
        details: dict[str, Any] = {}
        notices = []
        if len(relativized) >= limit:
            notices.append(f"{limit} results limit reached. Use limit={limit * 2} for more, or refine pattern")
            details["resultLimitReached"] = limit
        if truncation["truncated"]:
            notices.append(f"{format_size(DEFAULT_MAX_BYTES)} limit reached")
            details["truncation"] = truncation
        if notices:
            output += f"\n\n[{'. '.join(notices)}]"
        return {"content": [{"type": "text", "text": output}], "details": details or None}

    return ToolDefinition(
        name="find",
        label="find",
        description="Search for files by glob pattern. Returns matching file paths relative to the search directory. Respects .gitignore. Output is truncated to 1000 results or 50KB (whichever is hit first).",
        prompt_snippet="Find files by glob pattern (respects .gitignore)",
        parameters=schema,
        execute=execute,
    )


def build_system_prompt(
    *,
    cwd: Path,
    selected_tools: list[str],
    tool_snippets: dict[str, str],
    prompt_guidelines: list[str],
    custom_prompt: str | None,
    append_system_prompt: str | None,
    context_files: list[dict[str, str]],
    skills: list[dict[str, Any]],
) -> str:
    prompt_cwd = str(cwd).replace("\\", "/")
    date = datetime.now().strftime("%Y-%m-%d")
    append_section = f"\n\n{append_system_prompt}" if append_system_prompt else ""
    if custom_prompt:
        prompt = custom_prompt
        if append_section:
            prompt += append_section
        prompt = append_project_context(prompt, context_files)
        if (not selected_tools or "read" in selected_tools) and skills:
            prompt += format_skills_for_prompt(skills)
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

    has_bash = "bash" in selected_tools
    has_grep = "grep" in selected_tools
    has_find = "find" in selected_tools
    has_ls = "ls" in selected_tools
    has_read = "read" in selected_tools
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
    guidelines = "\n".join(f"- {guideline}" for guideline in guidelines_list)
    readme_path, docs_path, examples_path = pi_documentation_paths()
    prompt = f"""You are an expert coding assistant operating inside pi, a coding agent harness. You help users by reading files, executing commands, editing code, and writing new files.

Available tools:
{tools_list}

In addition to the tools above, you may have access to other custom tools depending on the project.

Guidelines:
{guidelines}

Pi documentation (read only when the user asks about pi itself, its SDK, extensions, themes, skills, or TUI):
- Main documentation: {readme_path}
- Additional docs: {docs_path}
- Examples: {examples_path} (extensions, custom tools, SDK)
- When asked about: extensions (docs/extensions.md, examples/extensions/), themes (docs/themes.md), skills (docs/skills.md), prompt templates (docs/prompt-templates.md), TUI components (docs/tui.md), keybindings (docs/keybindings.md), SDK integrations (docs/sdk.md), custom providers (docs/custom-provider.md), adding models (docs/models.md), pi packages (docs/packages.md)
- When working on pi topics, read the docs and examples, and follow .md cross-references before implementing
- Always read pi .md files completely and follow links to related docs (e.g., tui.md for TUI API details)"""
    if append_section:
        prompt += append_section
    prompt = append_project_context(prompt, context_files)
    if has_read and skills:
        prompt += format_skills_for_prompt(skills)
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


def pi_documentation_paths() -> tuple[str, str, str]:
    base = Path(__file__).resolve().parents[2] / "pi-coding-agent-compat"
    return (str((base / "README.md").resolve()), str((base / "docs").resolve()), str((base / "examples").resolve()))


def resolve_prompt_input(input_value: str | None, cwd: Path) -> str | None:
    if not input_value:
        return None
    path = Path(input_value)
    if not path.is_absolute():
        path = cwd / path
    if path.exists():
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


def load_explicit_skills(paths: list[str], cwd: Path) -> list[dict[str, Any]]:
    skills = []
    for raw_path in paths:
        path = Path(raw_path)
        if not path.is_absolute():
            path = cwd / path
        if path.is_dir():
            skill_file = path / "SKILL.md"
        else:
            skill_file = path
        if not skill_file.exists():
            continue
        text = skill_file.read_text(encoding="utf-8")
        frontmatter = parse_simple_frontmatter(text)
        description = str(frontmatter.get("description") or "").strip()
        if not description:
            continue
        skills.append(
            {
                "name": str(frontmatter.get("name") or skill_file.parent.name),
                "description": description,
                "filePath": str(skill_file),
                "disableModelInvocation": frontmatter.get("disable-model-invocation") is True,
            }
        )
    return skills


def parse_simple_frontmatter(text: str) -> dict[str, Any]:
    if not text.startswith("---\n"):
        return {}
    end = text.find("\n---", 4)
    if end == -1:
        return {}
    result: dict[str, Any] = {}
    for line in text[4:end].splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        value = value.strip().strip("'").strip('"')
        if value.lower() == "true":
            result[key.strip()] = True
        elif value.lower() == "false":
            result[key.strip()] = False
        else:
            result[key.strip()] = value
    return result


def format_skills_for_prompt(skills: list[dict[str, Any]]) -> str:
    visible = [skill for skill in skills if not skill.get("disableModelInvocation")]
    if not visible:
        return ""
    lines = [
        "\n\nThe following skills provide specialized instructions for specific tasks.",
        "Use the read tool to load a skill's file when the task matches its description.",
        "When a skill file references a relative path, resolve it against the skill directory (parent of SKILL.md / dirname of the path) and use that absolute path in tool commands.",
        "",
        "<available_skills>",
    ]
    for skill in visible:
        lines.append("  <skill>")
        lines.append(f"    <name>{escape_xml(skill['name'])}</name>")
        lines.append(f"    <description>{escape_xml(skill['description'])}</description>")
        lines.append(f"    <location>{escape_xml(skill['filePath'])}</location>")
        lines.append("  </skill>")
    lines.append("</available_skills>")
    return "\n".join(lines)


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
    return usage


def validate_tool_arguments(tool: ToolDefinition, args: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(args, dict):
        raise ValueError(format_validation_error(tool.name, "root", "Expected object", args))
    schema = tool.parameters
    coerced = coerce_object(args, schema)
    required = schema.get("required") or []
    errors = []
    for key in required:
        if key not in coerced:
            errors.append(f"  - {key}: Expected required property")
    properties = schema.get("properties") or {}
    for key, value in coerced.items():
        prop_schema = properties.get(key)
        if prop_schema is None:
            if schema.get("additionalProperties") is False:
                errors.append(f"  - {key}: Unexpected property")
            continue
        errors.extend(validate_schema_value(value, prop_schema, key))
    if errors:
        error_text = "\n".join(errors)
        raise ValueError(f"Validation failed for tool \"{tool.name}\":\n{error_text}\n\nReceived arguments:\n{json.dumps(args, indent=2, ensure_ascii=False)}")
    return coerced


def coerce_object(args: dict[str, Any], schema: dict[str, Any]) -> dict[str, Any]:
    properties = schema.get("properties") or {}
    result = dict(args)
    for key, prop_schema in properties.items():
        if key in result:
            result[key] = coerce_value(result[key], prop_schema)
    return result


def coerce_value(value: Any, schema: dict[str, Any]) -> Any:
    expected = schema.get("type")
    if expected == "number" and isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    if expected == "boolean" and isinstance(value, str):
        if value.lower() == "true":
            return True
        if value.lower() == "false":
            return False
    if expected == "string" and not isinstance(value, (dict, list)) and value is not None:
        return str(value)
    if expected == "array" and isinstance(value, list):
        return [coerce_value(item, schema.get("items") or {}) for item in value]
    if expected == "object" and isinstance(value, dict):
        return coerce_object(value, schema)
    return value


def validate_schema_value(value: Any, schema: dict[str, Any], path: str) -> list[str]:
    expected = schema.get("type")
    errors = []
    if expected == "string" and not isinstance(value, str):
        errors.append(f"  - {path}: Expected string")
    elif expected == "number" and not isinstance(value, (int, float)):
        errors.append(f"  - {path}: Expected number")
    elif expected == "boolean" and not isinstance(value, bool):
        errors.append(f"  - {path}: Expected boolean")
    elif expected == "array":
        if not isinstance(value, list):
            errors.append(f"  - {path}: Expected array")
        else:
            item_schema = schema.get("items") or {}
            for index, item in enumerate(value):
                errors.extend(validate_schema_value(item, item_schema, f"{path}.{index}"))
    elif expected == "object":
        if not isinstance(value, dict):
            errors.append(f"  - {path}: Expected object")
        else:
            for key in schema.get("required") or []:
                if key not in value:
                    errors.append(f"  - {path}.{key}: Expected required property")
            for key, item in value.items():
                prop_schema = (schema.get("properties") or {}).get(key)
                if prop_schema is None:
                    if schema.get("additionalProperties") is False:
                        errors.append(f"  - {path}.{key}: Unexpected property")
                    continue
                errors.extend(validate_schema_value(item, prop_schema, f"{path}.{key}"))
    return errors


def format_validation_error(tool_name: str, path: str, message: str, args: Any) -> str:
    return f"Validation failed for tool \"{tool_name}\":\n  - {path}: {message}\n\nReceived arguments:\n{json.dumps(args, indent=2, ensure_ascii=False)}"


def prepare_edit_arguments(input_args: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(input_args, dict):
        return input_args
    args = dict(input_args)
    if isinstance(args.get("edits"), str):
        try:
            parsed = json.loads(args["edits"])
            if isinstance(parsed, list):
                args["edits"] = parsed
        except Exception:
            pass
    if isinstance(args.get("oldText"), str) and isinstance(args.get("newText"), str):
        edits = list(args.get("edits") or [])
        edits.append({"oldText": args["oldText"], "newText": args["newText"]})
        args.pop("oldText", None)
        args.pop("newText", None)
        args["edits"] = edits
    return args


def create_error_tool_result(message: str) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": message}], "details": {}}


def default_pi_max_tokens(model_max_tokens: int) -> int | None:
    if model_max_tokens > 0:
        return min(model_max_tokens, 32000)
    return None


def map_deepseek_reasoning_effort(effort: str) -> str:
    if effort in {"xhigh", "max"}:
        return "max"
    return "high"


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


def detect_line_ending(content: str) -> str:
    crlf = content.find("\r\n")
    lf = content.find("\n")
    if lf == -1 or crlf == -1:
        return "\n"
    return "\r\n" if crlf < lf else "\n"


def normalize_to_lf(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def restore_line_endings(text: str, ending: str) -> str:
    return text.replace("\n", "\r\n") if ending == "\r\n" else text


def strip_bom(content: str) -> tuple[str, str]:
    if content.startswith("\ufeff"):
        return "\ufeff", content[1:]
    return "", content


def normalize_for_fuzzy_match(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    normalized = "\n".join(line.rstrip() for line in normalized.split("\n"))
    normalized = normalized.replace("\u2018", "'").replace("\u2019", "'").replace("\u201a", "'").replace("\u201b", "'")
    normalized = normalized.replace("\u201c", '"').replace("\u201d", '"').replace("\u201e", '"').replace("\u201f", '"')
    normalized = normalized.translate(
        str.maketrans({"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2015": "-", "\u2212": "-"})
    )
    normalized = normalized.translate(
        str.maketrans({"\u00a0": " ", "\u2002": " ", "\u2003": " ", "\u2004": " ", "\u2005": " ", "\u2006": " ", "\u2007": " ", "\u2008": " ", "\u2009": " ", "\u200a": " ", "\u202f": " ", "\u205f": " ", "\u3000": " "})
    )
    return normalized


def fuzzy_find_text(content: str, old_text: str) -> tuple[bool, int, int, bool, str]:
    exact = content.find(old_text)
    if exact != -1:
        return True, exact, len(old_text), False, content
    fuzzy_content = normalize_for_fuzzy_match(content)
    fuzzy_old = normalize_for_fuzzy_match(old_text)
    fuzzy_index = fuzzy_content.find(fuzzy_old)
    if fuzzy_index == -1:
        return False, -1, 0, False, content
    return True, fuzzy_index, len(fuzzy_old), True, fuzzy_content


def count_occurrences(content: str, old_text: str) -> int:
    fuzzy_content = normalize_for_fuzzy_match(content)
    fuzzy_old = normalize_for_fuzzy_match(old_text)
    return fuzzy_content.count(fuzzy_old)


def apply_edits_to_normalized_content(normalized_content: str, edits: list[dict[str, str]], path: str) -> tuple[str, str]:
    normalized_edits = [{"oldText": normalize_to_lf(edit["oldText"]), "newText": normalize_to_lf(edit["newText"])} for edit in edits]
    for index, edit in enumerate(normalized_edits):
        if len(edit["oldText"]) == 0:
            if len(normalized_edits) == 1:
                raise ValueError(f"oldText must not be empty in {path}.")
            raise ValueError(f"edits[{index}].oldText must not be empty in {path}.")
    initial = [fuzzy_find_text(normalized_content, edit["oldText"]) for edit in normalized_edits]
    base_content = normalize_for_fuzzy_match(normalized_content) if any(match[3] for match in initial) else normalized_content
    matched = []
    total = len(normalized_edits)
    for index, edit in enumerate(normalized_edits):
        found, match_index, match_length, _used, _content = fuzzy_find_text(base_content, edit["oldText"])
        if not found:
            if total == 1:
                raise ValueError(f"Could not find the exact text in {path}. The old text must match exactly including all whitespace and newlines.")
            raise ValueError(f"Could not find edits[{index}] in {path}. The oldText must match exactly including all whitespace and newlines.")
        occurrences = count_occurrences(base_content, edit["oldText"])
        if occurrences > 1:
            if total == 1:
                raise ValueError(f"Found {occurrences} occurrences of the text in {path}. The text must be unique. Please provide more context to make it unique.")
            raise ValueError(f"Found {occurrences} occurrences of edits[{index}] in {path}. Each oldText must be unique. Please provide more context to make it unique.")
        matched.append({"editIndex": index, "matchIndex": match_index, "matchLength": match_length, "newText": edit["newText"]})
    matched.sort(key=lambda item: item["matchIndex"])
    for index in range(1, len(matched)):
        previous = matched[index - 1]
        current = matched[index]
        if previous["matchIndex"] + previous["matchLength"] > current["matchIndex"]:
            raise ValueError(f"edits[{previous['editIndex']}] and edits[{current['editIndex']}] overlap in {path}. Merge them into one edit or target disjoint regions.")
    new_content = base_content
    for edit in reversed(matched):
        new_content = new_content[: edit["matchIndex"]] + edit["newText"] + new_content[edit["matchIndex"] + edit["matchLength"] :]
    if base_content == new_content:
        if total == 1:
            raise ValueError(f"No changes made to {path}. The replacement produced identical content. This might indicate an issue with special characters or the text not existing as expected.")
        raise ValueError(f"No changes made to {path}. The replacements produced identical content.")
    return base_content, new_content


def generate_diff_string(old_content: str, new_content: str, context_lines: int = 4) -> dict[str, Any]:
    import difflib

    old_lines = old_content.split("\n")
    new_lines = new_content.split("\n")
    diff = list(difflib.ndiff(old_lines, new_lines))
    output = []
    old_num = 1
    new_num = 1
    width = len(str(max(len(old_lines), len(new_lines))))
    first_changed = None
    for line in diff:
        tag = line[:2]
        text = line[2:]
        if tag == "  ":
            old_num += 1
            new_num += 1
            continue
        if tag == "- ":
            output.append(f"-{str(old_num).rjust(width)} {text}")
            old_num += 1
            if first_changed is None:
                first_changed = new_num
        elif tag == "+ ":
            output.append(f"+{str(new_num).rjust(width)} {text}")
            new_num += 1
            if first_changed is None:
                first_changed = new_num
    return {"diff": "\n".join(output), "firstChangedLine": first_changed}


def repair_json(value: str) -> str:
    repaired = []
    in_string = False
    index = 0
    valid_escapes = {'"', "\\", "/", "b", "f", "n", "r", "t", "u"}
    while index < len(value):
        char = value[index]
        if not in_string:
            repaired.append(char)
            if char == '"':
                in_string = True
            index += 1
            continue
        if char == '"':
            repaired.append(char)
            in_string = False
            index += 1
            continue
        if char == "\\":
            next_char = value[index + 1] if index + 1 < len(value) else None
            if next_char == "u" and re.match(r"^[0-9a-fA-F]{4}$", value[index + 2 : index + 6]):
                repaired.append(value[index : index + 6])
                index += 6
                continue
            if next_char in valid_escapes:
                repaired.append("\\" + next_char)
                index += 2
                continue
            repaired.append("\\\\")
            index += 1
            continue
        code = ord(char)
        if 0 <= code <= 0x1F:
            repaired.append({"\b": "\\b", "\f": "\\f", "\n": "\\n", "\r": "\\r", "\t": "\\t"}.get(char, f"\\u{code:04x}"))
        else:
            repaired.append(char)
        index += 1
    return "".join(repaired)


def truncate_head(content: str, options: dict[str, int] | None = None) -> dict[str, Any]:
    max_lines = (options or {}).get("maxLines", DEFAULT_MAX_LINES)
    max_bytes = (options or {}).get("maxBytes", DEFAULT_MAX_BYTES)
    total_bytes = byte_len(content)
    lines = content.split("\n")
    total_lines = len(lines)
    if total_lines <= max_lines and total_bytes <= max_bytes:
        return truncation_result(content, False, None, total_lines, total_bytes, total_lines, total_bytes, False, False, max_lines, max_bytes)
    if byte_len(lines[0]) > max_bytes:
        return truncation_result("", True, "bytes", total_lines, total_bytes, 0, 0, False, True, max_lines, max_bytes)
    output_lines = []
    output_bytes = 0
    truncated_by = "lines"
    for index, line in enumerate(lines[:max_lines]):
        line_bytes = byte_len(line) + (1 if index > 0 else 0)
        if output_bytes + line_bytes > max_bytes:
            truncated_by = "bytes"
            break
        output_lines.append(line)
        output_bytes += line_bytes
    if len(output_lines) >= max_lines and output_bytes <= max_bytes:
        truncated_by = "lines"
    output = "\n".join(output_lines)
    return truncation_result(output, True, truncated_by, total_lines, total_bytes, len(output_lines), byte_len(output), False, False, max_lines, max_bytes)


def truncate_tail(content: str, options: dict[str, int] | None = None) -> dict[str, Any]:
    max_lines = (options or {}).get("maxLines", DEFAULT_MAX_LINES)
    max_bytes = (options or {}).get("maxBytes", DEFAULT_MAX_BYTES)
    total_bytes = byte_len(content)
    lines = content.split("\n")
    total_lines = len(lines)
    if total_lines <= max_lines and total_bytes <= max_bytes:
        return truncation_result(content, False, None, total_lines, total_bytes, total_lines, total_bytes, False, False, max_lines, max_bytes)
    output_lines = []
    output_bytes = 0
    truncated_by = "lines"
    last_line_partial = False
    for line in reversed(lines):
        if len(output_lines) >= max_lines:
            break
        line_bytes = byte_len(line) + (1 if output_lines else 0)
        if output_bytes + line_bytes > max_bytes:
            truncated_by = "bytes"
            if not output_lines:
                truncated_line = truncate_string_to_bytes_from_end(line, max_bytes)
                output_lines.insert(0, truncated_line)
                output_bytes = byte_len(truncated_line)
                last_line_partial = True
            break
        output_lines.insert(0, line)
        output_bytes += line_bytes
    if len(output_lines) >= max_lines and output_bytes <= max_bytes:
        truncated_by = "lines"
    output = "\n".join(output_lines)
    return truncation_result(output, True, truncated_by, total_lines, total_bytes, len(output_lines), byte_len(output), last_line_partial, False, max_lines, max_bytes)


def truncation_result(
    content: str,
    truncated: bool,
    truncated_by: str | None,
    total_lines: int,
    total_bytes: int,
    output_lines: int,
    output_bytes: int,
    last_line_partial: bool,
    first_line_exceeds_limit: bool,
    max_lines: int,
    max_bytes: int,
) -> dict[str, Any]:
    return {
        "content": content,
        "truncated": truncated,
        "truncatedBy": truncated_by,
        "totalLines": total_lines,
        "totalBytes": total_bytes,
        "outputLines": output_lines,
        "outputBytes": output_bytes,
        "lastLinePartial": last_line_partial,
        "firstLineExceedsLimit": first_line_exceeds_limit,
        "maxLines": max_lines,
        "maxBytes": max_bytes,
    }


def truncate_string_to_bytes_from_end(value: str, max_bytes: int) -> str:
    data = value.encode("utf-8")
    if len(data) <= max_bytes:
        return value
    start = len(data) - max_bytes
    while start < len(data) and (data[start] & 0xC0) == 0x80:
        start += 1
    return data[start:].decode("utf-8", errors="ignore")


def truncate_line(line: str, max_chars: int = GREP_MAX_LINE_LENGTH) -> tuple[str, bool]:
    if len(line) <= max_chars:
        return line, False
    return f"{line[:max_chars]}... [truncated]", True


def format_size(bytes_count: int) -> str:
    if bytes_count < 1024:
        return f"{bytes_count}B"
    if bytes_count < 1024 * 1024:
        return f"{bytes_count / 1024:.1f}KB"
    return f"{bytes_count / (1024 * 1024):.1f}MB"


def byte_len(value: str) -> int:
    return len(value.encode("utf-8"))


def temp_bash_output_path() -> str:
    return str(Path(tempfile.gettempdir()) / f"pi-bash-{os.urandom(8).hex()}.log")


UNICODE_SPACES = re.compile(r"[\u00A0\u2000-\u200A\u202F\u205F\u3000]")


def expand_path(file_path: str) -> str:
    normalized = UNICODE_SPACES.sub(" ", file_path[1:] if file_path.startswith("@") else file_path)
    if normalized == "~":
        return str(Path.home())
    if normalized.startswith("~/"):
        return str(Path.home()) + normalized[1:]
    return normalized


def resolve_to_cwd(file_path: str, cwd: Path) -> Path:
    expanded = expand_path(file_path)
    path = Path(expanded)
    return path if path.is_absolute() else (cwd / path).resolve()


def resolve_read_path(file_path: str, cwd: Path) -> Path:
    resolved = resolve_to_cwd(file_path, cwd)
    if resolved.exists():
        return resolved
    nfd_variant = unicodedata.normalize("NFD", str(resolved))
    variants = [
        str(resolved).replace(" AM.", "\u202fAM.").replace(" PM.", "\u202fPM."),
        nfd_variant,
        str(resolved).replace("'", "\u2019"),
        nfd_variant.replace("'", "\u2019"),
    ]
    for variant in variants:
        candidate = Path(variant)
        if variant != str(resolved) and candidate.exists():
            return candidate
    return resolved


def detect_supported_image_mime_type(path: Path) -> str | None:
    data = path.read_bytes()[:16]
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"GIF87a") or data.startswith(b"GIF89a"):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    guessed, _ = mimetypes.guess_type(path)
    return guessed if guessed in {"image/png", "image/jpeg", "image/gif", "image/webp"} else None


def sanitize_surrogates(text: str) -> str:
    return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


def escape_xml(value: str) -> str:
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&apos;")
    )


def parse_timestamp_ms(value: str | None) -> int:
    if not value:
        return now_ms()
    try:
        return int(datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp() * 1000)
    except Exception:
        return now_ms()


def now_ms() -> int:
    return int(time.time() * 1000)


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
    agent = PythonPiAgent(
        task=task,
        config=config,
        recorder_base_url=payload["recorder_base_url"],
        pi_agent_dir=Path(payload["pi_agent_dir"]),
        session_dir=Path(payload["session_dir"]),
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


def _terminate_process_group(process: subprocess.Popen[Any], sig: signal.Signals) -> None:
    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:
        return
    except Exception:
        process.kill()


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
