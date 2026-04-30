from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

from terminal_agent_data_gen.agent.runtime import assistant_from_response
from terminal_agent_data_gen.agent.agent import Agent
from terminal_agent_data_gen.agent.compactors.default import CompactionContext, estimate_context_tokens
from terminal_agent_data_gen.agent.tools import default_agent_max_tokens, map_deepseek_reasoning_effort, now_ms
from terminal_agent_data_gen.config import AppConfig
from terminal_agent_data_gen.dataset import TaskSpec
from terminal_agent_data_gen.sequence import SequenceLengthValidator
from terminal_agent_data_gen.util import utc_now, write_json

from .prompts import TERMINUS_JSON_TEMPLATE, TIMEOUT_TEMPLATE
from .terminus_json_plain_parser import ParseResult, TerminusJSONPlainParser


@dataclass
class LocalTmuxSession:
    session_name: str
    cwd: Path
    log_path: Path
    pane_width: int = 160
    pane_height: int = 40

    def start(self) -> None:
        subprocess.run(["tmux", "kill-session", "-t", self.session_name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        command = [
            "tmux",
            "new-session",
            "-x",
            str(self.pane_width),
            "-y",
            str(self.pane_height),
            "-d",
            "-s",
            self.session_name,
            "bash --login",
        ]
        result = subprocess.run(command, cwd=self.cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if result.returncode != 0:
            raise RuntimeError(f"Failed to start tmux session: {result.stderr}")
        subprocess.run(["tmux", "set-option", "-t", self.session_name, "history-limit", "10000000"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["tmux", "pipe-pane", "-t", self.session_name, f"cat > {shlex.quote(str(self.log_path))}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )

    def stop(self) -> None:
        subprocess.run(["tmux", "kill-session", "-t", self.session_name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def capture_pane(self, capture_entire: bool = False) -> str:
        command = ["tmux", "capture-pane", "-p", "-t", self.session_name]
        if capture_entire:
            command[2:2] = ["-S", "-"]
        result = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return result.stdout or ""

    def send_keys(self, keystrokes: str, duration: float) -> None:
        if keystrokes:
            key = keystrokes.strip()
            if key in {"C-c", "C-d", "C-z"}:
                command = ["tmux", "send-keys", "-t", self.session_name, key]
            else:
                command = ["tmux", "send-keys", "-t", self.session_name, keystrokes]
            result = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if result.returncode != 0:
                raise RuntimeError(f"Failed to send tmux keys: {result.stderr}")
        time.sleep(max(0.0, min(float(duration), 60.0)))


class Terminus2Runtime:
    def __init__(self, payload: dict[str, Any]):
        self.config = AppConfig.from_mapping(payload["config"])
        self.task = _task_from_payload(payload["task"])
        self.recorder_base_url = payload["recorder_base_url"].rstrip("/")
        self.rollout_dir = Path(payload["rollout_dir"])
        self.session_dir = Path(payload["session_dir"])
        self.parser = TerminusJSONPlainParser()
        self.client = httpx.Client(timeout=httpx.Timeout(self.config.recorder.forward_timeout_seconds))
        self.sequence_validator = SequenceLengthValidator.from_config(self.config)
        self.messages: list[dict[str, Any]] = []
        self.entries: list[dict[str, Any]] = []
        self.session = LocalTmuxSession(
            session_name=payload.get("session_name") or f"terminus-2-{uuid.uuid4().hex[:12]}",
            cwd=self.task.workspace_dir,
            log_path=self.rollout_dir / "terminus_2.pane",
        )
        self.max_turns = _max_turns_from_args(self.config.agent.extra_args)
        self.pending_completion = False
        self._previous_capture: str | None = None

    def run(self) -> None:
        self._emit({"type": "agent_start", "agent": "terminus_2"})
        try:
            self.session.start()
            terminal_state = self.session.capture_pane()
            prompt = TERMINUS_JSON_TEMPLATE.format(instruction=self.task.prompt, terminal_state=terminal_state)
            for turn in range(1, self.max_turns + 1):
                self._emit({"type": "turn_start", "turn": turn})
                assistant = self._chat(prompt)
                text = _assistant_text(assistant)
                parse_result = self.parser.parse_response(text)
                self._emit_parse(turn, assistant, parse_result)
                if parse_result.error:
                    prompt = self._parse_error_prompt(parse_result, text)
                    continue
                for command in parse_result.commands:
                    self._emit({"type": "tool_execution_start", "toolName": "tmux_keystrokes", "args": {"keystrokes": command.keystrokes, "duration": command.duration}})
                    try:
                        self.session.send_keys(command.keystrokes, command.duration)
                    except Exception as exc:
                        self._emit({"type": "tool_execution_end", "toolName": "tmux_keystrokes", "isError": True, "result": str(exc)})
                        prompt = TIMEOUT_TEMPLATE.format(command=command.keystrokes, timeout_sec=command.duration, terminal_state=self.session.capture_pane())
                        break
                    self._emit({"type": "tool_execution_end", "toolName": "tmux_keystrokes", "isError": False, "result": self.session.capture_pane()})
                else:
                    terminal_state = self._incremental_terminal_state()
                    if parse_result.is_task_complete:
                        if self.pending_completion:
                            self._emit({"type": "agent_end", "status": "success", "turn": turn})
                            return
                        self.pending_completion = True
                        prompt = self._completion_confirmation_prompt(terminal_state)
                        continue
                    self.pending_completion = False
                    prompt = TERMINUS_JSON_TEMPLATE.format(instruction=self.task.prompt, terminal_state=terminal_state)
            raise RuntimeError(f"Terminus-2 reached max_turns={self.max_turns}")
        finally:
            self.session.stop()
            self.client.close()

    def _chat(self, prompt: str) -> dict[str, Any]:
        message = {"role": "user", "content": prompt}
        self._append_message(message)
        self._check_compaction()
        response = self.client.post(
            f"{self.recorder_base_url}/chat/completions",
            headers={"authorization": "Bearer record-only", "content-type": "application/json"},
            json=self._payload(self.messages),
        )
        response.raise_for_status()
        assistant = assistant_from_response(response.json(), self.config)
        self._append_message(_assistant_to_openai_message(assistant))
        return assistant

    def _append_message(self, message: dict[str, Any]) -> None:
        self.messages.append(message)
        entry = {
            "type": "message",
            "id": str(uuid.uuid4()),
            "timestamp": datetime.now().isoformat(),
            "message": message,
        }
        self.entries.append(entry)

    def _check_compaction(self) -> None:
        compactor = Agent._compactor_from_path(self.config.agent.compactor)
        if compactor is None or not self.messages or self.messages[-1].get("role") == "assistant":
            return
        context_window = self._sequence_context_limit()
        if context_window <= 0:
            return
        reserve_tokens = min(16384, max(512, context_window // 4))
        keep_recent_tokens = min(20000, max(1024, context_window // 2))
        if self._count_prompt_tokens_for_messages(self.messages) <= context_window - reserve_tokens:
            return
        settings = {
            "enabled": True,
            "reserveTokens": reserve_tokens,
            "keepRecentTokens": keep_recent_tokens,
            "contextWindow": context_window,
            "maxOutputTokens": self.config.model.max_tokens,
        }
        context = CompactionContext(
            entries=self.entries,
            settings=settings,
            chat_assistant=self._chat_assistant_for_compaction,
            token_counter=self._count_prompt_tokens_for_messages,
        )
        compacted = compactor(self.messages, context)
        if compacted is None or context.result is None:
            return
        self.messages = compacted
        self.entries.append(
            {
                "type": "compaction",
                "id": str(uuid.uuid4()),
                "timestamp": datetime.now().isoformat(),
                "summary": context.result["summary"],
                "firstKeptEntryId": context.result["firstKeptEntryId"],
                "tokensBefore": context.result["tokensBefore"],
                "details": context.result["details"],
                "fromHook": False,
            }
        )
        self._emit({"type": "compaction", "result": context.result})

    def _chat_assistant_for_compaction(self, messages: list[dict[str, Any]], system_prompt: str, max_tokens: int) -> dict[str, Any]:
        response = self.client.post(
            f"{self.recorder_base_url}/chat/completions",
            headers={"authorization": "Bearer record-only", "content-type": "application/json"},
            json=self._payload(messages, max_tokens=max_tokens),
        )
        response.raise_for_status()
        return assistant_from_response(response.json(), self.config)

    def _payload(self, messages: list[dict[str, Any]], *, max_tokens: int | None = None) -> dict[str, Any]:
        payload = self._base_payload(messages)
        token_limit = max_tokens if max_tokens is not None else default_agent_max_tokens(self.config.model.max_tokens)
        token_limit = self._bounded_completion_tokens(payload, token_limit)
        if token_limit:
            payload["max_completion_tokens"] = token_limit
        return payload

    def _base_payload(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.config.model.id,
            "messages": messages,
            "stream": False,
            "store": False,
        }
        if self.config.model.thinking_enabled:
            payload["thinking"] = {"type": "enabled"}
            payload["reasoning_effort"] = map_deepseek_reasoning_effort(self.config.model.reasoning_effort)
        else:
            payload["thinking"] = {"type": "disabled"}
        return payload

    def _bounded_completion_tokens(self, payload: dict[str, Any], requested_max_tokens: int | None) -> int | None:
        if self.sequence_validator is None:
            return requested_max_tokens
        return self.sequence_validator.completion_token_budget(payload, requested_max_tokens)

    def _count_prompt_tokens_for_messages(self, messages: list[dict[str, Any]]) -> int:
        if self.sequence_validator is None:
            return int(estimate_context_tokens(messages)["tokens"] or 0)
        return self.sequence_validator.count_prompt_tokens(self._base_payload(messages))

    def _sequence_context_limit(self) -> int:
        if self.sequence_validator is not None:
            return self.sequence_validator.max_sequence_length
        return int(self.config.model.context_window or 0)

    def _emit_parse(self, turn: int, assistant: dict[str, Any], parse_result: ParseResult) -> None:
        self._emit(
            {
                "type": "message",
                "turn": turn,
                "message": assistant,
                "terminusParse": {
                    "commands": [command.__dict__ for command in parse_result.commands],
                    "taskComplete": parse_result.is_task_complete,
                    "error": parse_result.error,
                    "warning": parse_result.warning,
                    "analysis": parse_result.analysis,
                    "plan": parse_result.plan,
                },
            }
        )

    def _parse_error_prompt(self, parse_result: ParseResult, text: str) -> str:
        return (
            "Your previous response could not be parsed as Terminus-2 JSON.\n\n"
            f"Parse error:\n{parse_result.error}\n\n"
            f"Warnings:\n{parse_result.warning or '(none)'}\n\n"
            f"Previous response:\n{text}\n\n"
            "Return exactly one valid JSON object using analysis, plan, commands, and optional task_complete."
        )

    def _completion_confirmation_prompt(self, terminal_output: str) -> str:
        return (
            f"Current terminal state:\n{terminal_output}\n\n"
            "Are you sure you want to mark the task as complete? This will trigger your solution to be graded "
            'and you will not be able to make further corrections. If so, include "task_complete": true in your JSON response again.'
        )

    def _incremental_terminal_state(self) -> str:
        current = self.session.capture_pane(capture_entire=True)
        if self._previous_capture is None:
            self._previous_capture = current
            return "Current Terminal Screen:\n" + self.session.capture_pane()
        previous = self._previous_capture.strip()
        self._previous_capture = current
        if previous and previous in current:
            tail = current[current.rfind(previous) + len(previous) :]
            if tail.strip():
                return "New Terminal Output:\n" + tail
        return "Current Terminal Screen:\n" + self.session.capture_pane()

    def _emit(self, event: dict[str, Any]) -> None:
        event.setdefault("timestamp", now_ms())
        print(json.dumps(event, ensure_ascii=False, separators=(",", ":")), flush=True)


def _assistant_text(assistant: dict[str, Any]) -> str:
    return "\n".join(block.get("text", "") for block in assistant.get("content", []) if block.get("type") == "text")


def _assistant_to_openai_message(assistant: dict[str, Any]) -> dict[str, Any]:
    text = _assistant_text(assistant)
    message: dict[str, Any] = {"role": "assistant", "content": text}
    reasoning = "\n".join(block.get("thinking", "") for block in assistant.get("content", []) if block.get("type") == "thinking")
    if reasoning:
        message["reasoning_content"] = reasoning
    return message


def _max_turns_from_args(args: list[str]) -> int:
    if "--max-turns" in args:
        index = args.index("--max-turns")
        if index + 1 < len(args):
            return max(1, int(args[index + 1]))
    return 1_000_000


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


def run_child(input_path: Path) -> int:
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    runtime = Terminus2Runtime(payload)
    runtime.run()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--child", type=Path)
    args = parser.parse_args(argv)
    if not args.child:
        parser.error("This module is an internal Terminus-2 harness entrypoint.")
    try:
        return run_child(args.child)
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
