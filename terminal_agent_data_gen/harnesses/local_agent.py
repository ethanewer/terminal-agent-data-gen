from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

from terminal_agent_data_gen.config import AppConfig
from terminal_agent_data_gen.dataset import TaskSpec
from terminal_agent_data_gen.util import monotonic_ms, utc_now, write_json

from .agent_messages import (
    EMPTY_USAGE,
    SUMMARIZATION_SYSTEM_PROMPT,
    SUMMARIZATION_PROMPT,
    TURN_PREFIX_SUMMARIZATION_PROMPT,
    UPDATE_SUMMARIZATION_PROMPT,
    assistant_from_response,
    build_session_context,
    calculate_context_tokens,
    compute_file_lists,
    convert_messages_for_openai,
    convert_to_llm,
    format_file_operations,
    prepare_compaction,
    serialize_conversation,
)
from .agent_prompts import build_agent_system_prompt, load_project_context_files, resolve_prompt_input
from .agent_specs import (
    AgentDefinition,
    agent_definition_from_config,
    agent_definition_from_dict,
    agent_definition_to_dict,
    effective_tool_names,
)
from .agent_tools import (
    ToolDefinition,
    build_tool_definitions,
    create_error_tool_result,
    default_agent_max_tokens,
    map_deepseek_reasoning_effort,
    now_ms,
    terminate_process_group,
    validate_tool_arguments,
)
from .base import HarnessResult


CURRENT_SESSION_VERSION = 3
AGENT_CONFIG_DIR_NAME = ".agent"


class LocalAgentHarness:
    def __init__(self, definition: AgentDefinition | None = None):
        self.definition = definition

    def metadata(self) -> dict[str, Any]:
        return {
            "implementation": "local-python-agent",
            "compat_version": (self.definition or AgentDefinition()).version,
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
            "definition": agent_definition_to_dict(definition),
            "tools_resolved": [tool.api_definition() for tool in tools],
            "tool_names_resolved": [tool.name for tool in tools],
            "allowed_tools_effective": effective_tool_names(definition),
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
                "agent_definition": agent_definition_to_dict(definition),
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
        return [sys.executable, "-m", "terminal_agent_data_gen.harnesses.local_agent", "--child", str(input_path)]

    def _definition_from_config(self, config: AppConfig) -> AgentDefinition:
        return self.definition or agent_definition_from_config(config.agent)


def build_resolved_system_prompt(
    task: TaskSpec,
    config: AppConfig,
    agent_config_dir: Path,
    definition: AgentDefinition | None = None,
) -> str:
    definition = definition or agent_definition_from_config(config.agent)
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
        definition: AgentDefinition | None = None,
    ):
        self.task = task
        self.config = config
        self.recorder_base_url = recorder_base_url.rstrip("/")
        self.agent_config_dir = agent_config_dir
        self.definition = definition or agent_definition_from_config(config.agent)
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
    definition = agent_definition_from_dict(payload["agent_definition"]) if payload.get("agent_definition") else None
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
