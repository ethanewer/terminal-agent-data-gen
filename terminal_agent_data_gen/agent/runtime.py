from __future__ import annotations

import argparse
import copy
import json
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

from terminal_agent_data_gen.config import AppConfig
from terminal_agent_data_gen.dataset import TaskSpec
from terminal_agent_data_gen.sequence import SequenceLengthValidator

from .agent import Agent
from .compactors.default import CompactionContext, compaction_summary_message_content, estimate_context_tokens, should_replay_reasoning_content
from .tools import (
    ToolDefinition,
    create_error_tool_result,
    default_agent_max_tokens,
    map_deepseek_reasoning_effort,
    now_ms,
    repair_json,
    sanitize_surrogates,
    validate_tool_arguments,
)


CURRENT_SESSION_VERSION = 3

EMPTY_USAGE = {
    "input": 0,
    "output": 0,
    "cacheRead": 0,
    "cacheWrite": 0,
    "promptTokens": 0,
    "completionTokens": 0,
    "reasoningOutput": 0,
    "totalTokens": 0,
    "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": 0},
}


class Runtime:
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
        self.definition = definition or Agent.from_config(config.agent)
        self.session = SessionLog(task.workspace_dir, session_dir)
        self.messages: list[dict[str, Any]] = []
        self.entries: list[dict[str, Any]] = []
        self.last_assistant_message: dict[str, Any] | None = None
        self.system_prompt = self._build_system_prompt()
        self.tools = self._build_tools()
        self.sequence_validator = SequenceLengthValidator.from_config(config)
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
            self._check_compaction()
            assistant = self._chat_assistant(self.messages, self.system_prompt, self.tools)
            assistant = self._normalize_assistant_tool_calls(assistant)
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
                self._check_compaction()
                return

            tool_results = self._execute_tool_batch(assistant, tool_calls)
            for result in tool_results:
                self._append_message(result, emit=True)
            self._emit({"type": "turn_end", "message": assistant, "toolResults": tool_results})
            self._check_compaction()

    def _build_tools(self) -> list[ToolDefinition]:
        return self.definition.build_tool_definitions(self.task.workspace_dir)

    def _build_system_prompt(self) -> str:
        if self.config.agent.extensions:
            print(
                "Warning: Local agent harness does not execute JavaScript extension files; "
                "extension paths are preserved in metadata but ignored by this default harness.",
                file=sys.stderr,
            )
        return self.definition.resolve_system_prompt(self.task.workspace_dir)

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
        payload = self._base_chat_payload(messages, system_prompt, tools)
        token_limit = max_tokens if max_tokens is not None else default_agent_max_tokens(self.config.model.max_tokens)
        token_limit = self._bounded_completion_tokens(payload, token_limit)
        if token_limit:
            payload["max_completion_tokens"] = token_limit
        return payload

    def _base_chat_payload(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str,
        tools: list[ToolDefinition],
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.config.model.id,
            "messages": convert_messages_for_openai(messages, system_prompt, self.config),
            "stream": False,
            "store": False,
        }
        if tools:
            payload["tools"] = [tool.api_definition() for tool in tools]
        if self.config.model.thinking_enabled:
            payload["thinking"] = {"type": "enabled"}
            payload["reasoning_effort"] = map_deepseek_reasoning_effort(self.config.model.reasoning_effort)
        else:
            payload["thinking"] = {"type": "disabled"}
        if tools:
            payload["parallel_tool_calls"] = False
        return payload

    def _bounded_completion_tokens(self, payload: dict[str, Any], requested_max_tokens: int | None) -> int | None:
        if self.sequence_validator is None:
            return requested_max_tokens
        return self.sequence_validator.completion_token_budget(payload, requested_max_tokens)

    def _count_prompt_tokens_for_messages(self, messages: list[dict[str, Any]]) -> int:
        if self.sequence_validator is None:
            return int(estimate_context_tokens(messages)["tokens"] or 0)
        payload = self._base_chat_payload(messages, self.system_prompt, self.tools)
        return self.sequence_validator.count_prompt_tokens(payload)

    def _sequence_context_limit(self) -> int:
        if self.sequence_validator is not None:
            return self.sequence_validator.max_sequence_length
        return int(self.config.model.context_window or 0)

    def _normalize_assistant_tool_calls(self, assistant: dict[str, Any]) -> dict[str, Any]:
        if not any(block.get("type") == "toolCall" for block in assistant.get("content", [])):
            return assistant
        normalized = copy.deepcopy(assistant)
        tool_by_name = {tool.name: tool for tool in self.tools}
        for block in normalized.get("content", []):
            if block.get("type") != "toolCall":
                continue
            tool = tool_by_name.get(block.get("name"))
            if not tool:
                continue
            block["toolKind"] = tool.label
            args = block.get("arguments", {})
            if tool.prepare_arguments:
                try:
                    block["arguments"] = tool.prepare_arguments(args)
                except Exception:
                    block["arguments"] = args
        return normalized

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

        def execute_one(
            item: tuple[dict[str, Any], ToolDefinition | None, dict[str, Any] | None, dict[str, Any] | None],
        ) -> tuple[str, dict[str, Any], bool, dict[str, Any]]:
            tool_call, tool, args, immediate_result = item
            if immediate_result is not None or tool is None or args is None:
                return tool_call["id"], immediate_result or create_error_tool_result("Tool execution failed"), True, tool_call
            try:
                result = tool.execute(args)
                return tool_call["id"], result, False, tool_call
            except Exception as exc:
                return tool_call["id"], create_error_tool_result(str(exc)), True, tool_call

        pending = [item for item in prepared if item[3] is None and item[1] is not None]
        for item in pending:
            call_id, result, is_error, call = execute_one(item)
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

    def _check_compaction(self) -> None:
        context_window = self._sequence_context_limit()
        if context_window <= 0:
            return
        reserve_tokens = 16384
        keep_recent_tokens = 20000
        reserve_tokens = min(reserve_tokens, max(512, context_window // 4))
        keep_recent_tokens = min(keep_recent_tokens, max(1024, context_window // 2))
        settings = {
            "enabled": True,
            "reserveTokens": reserve_tokens,
            "keepRecentTokens": keep_recent_tokens,
            "contextWindow": context_window,
            "maxOutputTokens": self.config.model.max_tokens,
        }
        context_tokens = self._count_prompt_tokens_for_messages(self.messages)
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
        compactor = self.definition.compactor
        if compactor is None or (self.messages and self.messages[-1].get("role") == "assistant"):
            self._emit(
                {"type": "compaction_end", "reason": "threshold", "result": None, "aborted": False, "willRetry": False}
            )
            return
        context = CompactionContext(
            entries=self.entries,
            settings=settings,
            chat_assistant=self._chat_assistant_for_compaction,
            token_counter=self._count_prompt_tokens_for_messages,
        )
        compacted_messages = compactor(self.messages, context)
        result = context.result
        if compacted_messages is None or result is None:
            self._emit(
                {"type": "compaction_end", "reason": "threshold", "result": None, "aborted": False, "willRetry": False}
            )
            return
        entry = self.session.append_compaction(
            result["summary"], result["firstKeptEntryId"], result["tokensBefore"], result["details"], False
        )
        self.entries.append(entry)
        self.messages = compacted_messages
        self._emit(
            {
                "type": "compaction_end",
                "reason": "threshold",
                "result": result,
                "aborted": False,
                "willRetry": False,
            }
        )

    def _chat_assistant_for_compaction(self, messages: list[dict[str, Any]], system_prompt: str, max_tokens: int) -> dict[str, Any]:
        return self._chat_assistant(messages, system_prompt, [], max_tokens=max_tokens)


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


def convert_messages_for_openai(messages: list[dict[str, Any]], system_prompt: str, config: AppConfig) -> list[dict[str, Any]]:
    params: list[dict[str, Any]] = []
    if system_prompt:
        params.append({"role": "system", "content": sanitize_surrogates(system_prompt)})
    transformed = transform_messages_for_replay(messages, config)
    for index, msg in enumerate(transformed):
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
            text = "".join(
                block.get("text", "")
                for block in msg.get("content", [])
                if block.get("type") == "text" and block.get("text", "").strip()
            )
            if text:
                assistant_msg["content"] = sanitize_surrogates(text)
            thinking_blocks = [
                block
                for block in msg.get("content", [])
                if block.get("type") == "thinking" and isinstance(block.get("thinking"), str) and block.get("thinking", "").strip()
            ]
            replay_reasoning = should_replay_reasoning_content(transformed, index)
            if thinking_blocks and replay_reasoning:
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
            if config.model.thinking_enabled and replay_reasoning and assistant_msg.get("reasoning_content") is None:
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
                    "content": [{"type": "text", "text": compaction_summary_message_content(msg)}],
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
    cache_write = details.get("cache_write_tokens") or 0
    if "prompt_cache_hit_tokens" in raw or "prompt_cache_miss_tokens" in raw:
        cache_read = raw.get("prompt_cache_hit_tokens") or 0
        input_tokens = raw.get("prompt_cache_miss_tokens")
        if input_tokens is None:
            input_tokens = max(0, prompt_tokens - cache_read - cache_write)
    else:
        reported_cached = details.get("cached_tokens") or 0
        cache_read = max(0, reported_cached - cache_write) if cache_write > 0 else reported_cached
        input_tokens = max(0, prompt_tokens - cache_read - cache_write)
    output_tokens = raw.get("completion_tokens") or 0
    completion_details = raw.get("completion_tokens_details") or {}
    reasoning_output = completion_details.get("reasoning_tokens") or 0
    total_tokens = raw.get("total_tokens") or input_tokens + output_tokens + cache_read + cache_write
    usage = {
        "input": input_tokens,
        "output": output_tokens,
        "cacheRead": cache_read,
        "cacheWrite": cache_write,
        "promptTokens": prompt_tokens or input_tokens + cache_read + cache_write,
        "completionTokens": output_tokens,
        "reasoningOutput": reasoning_output,
        "totalTokens": total_tokens,
        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": 0},
    }
    pricing = config.model.pricing_per_million_tokens
    usage["cost"]["input"] = input_tokens * pricing.get("input", 0.0) / 1_000_000
    usage["cost"]["output"] = output_tokens * pricing.get("output", 0.0) / 1_000_000
    usage["cost"]["cacheRead"] = cache_read * pricing.get("cache_read", 0.0) / 1_000_000
    usage["cost"]["cacheWrite"] = cache_write * pricing.get("cache_write", 0.0) / 1_000_000
    usage["cost"]["total"] = usage["cost"]["input"] + usage["cost"]["output"] + usage["cost"]["cacheRead"] + usage["cost"]["cacheWrite"]
    return usage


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
    definition = Agent.from_dict(payload["agent_definition"]) if payload.get("agent_definition") else None
    runtime = Runtime(
        task=task,
        config=config,
        recorder_base_url=payload["recorder_base_url"],
        agent_config_dir=Path(payload["agent_config_dir"]),
        session_dir=Path(payload["session_dir"]),
        definition=definition,
    )
    runtime.run()
    return 0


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
