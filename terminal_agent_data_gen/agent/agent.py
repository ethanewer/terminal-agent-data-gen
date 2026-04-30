from __future__ import annotations

import copy
import hashlib
import importlib
import os
import re
import signal
import subprocess
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from terminal_agent_data_gen.config import AppConfig
from terminal_agent_data_gen.dataset import TaskSpec
from terminal_agent_data_gen.util import monotonic_ms, utc_now, write_json

from .base import HarnessResult
from .tools import (
    Tool,
    ToolDefinition,
    build_tool_definitions as build_tool_definitions_for_specs,
    terminate_process_group,
    tool_from_dict,
    tool_to_dict,
)


CompactorFunction = Callable[[list[dict[str, Any]], Any], list[dict[str, Any]] | None]
SENSITIVE_ENV_NAME_RE = re.compile(
    r"(API[_-]?KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|OPENAI|DEEPSEEK|ANTHROPIC|"
    r"AWS_|AWS[A-Z0-9_]*KEY|AZURE|GOOGLE|GCP|HF_TOKEN|HUGGINGFACE)",
    re.IGNORECASE,
)


@dataclass
class Agent:
    system_prompt: str | None = None
    compactor: CompactorFunction | None = None
    tools: list[Tool] = field(default_factory=list)
    source_path: str | None = None
    source_commit: str | None = None
    source_content_sha256: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Agent":
        source = data.get("source") or {}
        return cls(
            system_prompt=data.get("system_prompt"),
            compactor=cls._compactor_from_path(data.get("compactor")),
            tools=[tool_from_dict(value) for value in data.get("tools", [])],
            source_path=data.get("source_path") or source.get("path"),
            source_commit=data.get("source_commit") or source.get("git_commit"),
            source_content_sha256=data.get("source_content_sha256") or source.get("content_sha256"),
        )

    @classmethod
    def from_config(cls, config: Any, base_agent: "Agent | None" = None) -> "Agent":
        if base_agent is None:
            from terminal_agent_data_gen.agent.agents.default import AGENT as base_agent
        return base_agent.configured(config)

    def to_dict(self) -> dict[str, Any]:
        return {
            "system_prompt": self.system_prompt,
            "compactor": self._compactor_to_path(self.compactor),
            "tools": [tool_to_dict(tool) for tool in self.tools],
            "source": self.source_metadata(),
        }

    def clone(self) -> "Agent":
        return Agent(
            system_prompt=self.system_prompt,
            compactor=self.compactor,
            tools=[
                Tool(
                    kind=tool.kind,
                    name=tool.name,
                    description=tool.description,
                    parameters=copy.deepcopy(tool.parameters),
                )
                for tool in self.tools
            ],
            source_path=self.source_path,
            source_commit=self.source_commit,
            source_content_sha256=self.source_content_sha256,
        )

    def configured(self, config: Any) -> "Agent":
        result = self.clone()
        result.system_prompt = config.system_prompt or self.system_prompt
        if getattr(config, "compactor", None) is not None:
            result.compactor = self._compactor_from_path(config.compactor)
        if config.allowed_tools is not None:
            allowed = set(config.allowed_tools)
            result.tools = [tool for tool in result.tools if tool.kind in allowed or tool.name in allowed]
        for tool in result.tools:
            if tool.kind in config.tool_names:
                tool.name = config.tool_names[tool.kind]
            if tool.kind in config.tool_descriptions:
                tool.description = config.tool_descriptions[tool.kind]
            for path, description in config.tool_parameter_descriptions.get(tool.kind, {}).items():
                self._set_parameter_description(tool.parameters, path, description)
        return result

    def build_tool_definitions(self, cwd: Path) -> list[ToolDefinition]:
        return build_tool_definitions_for_specs(cwd, list(self.tools))

    def resolve_system_prompt(self, cwd: Path) -> str:
        prompt_cwd = str(cwd).replace("\\", "/")
        template = self.system_prompt
        if template is None:
            from terminal_agent_data_gen.agent.agents.default import SYSTEM_PROMPT
            template = SYSTEM_PROMPT
        return template.replace("{cwd}", prompt_cwd)

    def source_metadata(self) -> dict[str, Any]:
        path = Path(self.source_path).resolve() if self.source_path else None
        return {
            "path": str(path) if path else None,
            "git_commit": self.source_commit or self._git_commit(path),
            "git_dirty": self._git_dirty(path),
            "content_sha256": self.source_content_sha256 or self._content_sha256(path),
        }

    def metadata(self) -> dict[str, Any]:
        return {
            "implementation": "local-python-agent",
            "api": "openai-completions",
            "transport": "non-streaming",
            "source": self.source_metadata(),
            "notes": (
                "Self-contained Python terminal-agent harness. "
                "The default agent keeps built-in tool schemas, tool result message format, DeepSeek V4 "
                "compatibility fields, and compaction prompts without depending on an external agent package."
            ),
        }

    def rollout_metadata(self, task: TaskSpec, config: AppConfig, rollout_dir: Path) -> dict[str, Any]:
        definition = self._definition_from_config(config)
        tools = definition.build_tool_definitions(task.workspace_dir)
        system_prompt = definition.resolve_system_prompt(task.workspace_dir)
        return {
            "source": definition.source_metadata(),
            "system_prompt_resolved": system_prompt,
            "definition": definition.to_dict(),
            "tools_resolved": [tool.api_definition() for tool in tools],
            "tool_names_resolved": [tool.name for tool in tools],
        }

    def run(self, task: TaskSpec, config: AppConfig, recorder_base_url: str, rollout_dir: Path) -> HarnessResult:
        agent_config = config.agent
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
                "task": self._task_payload(task),
                "agent_definition": definition.to_dict(),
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
        env["TERMINAL_AGENT_OUTPUT_DIR"] = str(rollout_dir / "artifacts")
        env["TERMINAL_AGENT_TELEMETRY"] = "0"
        env["TERMINAL_AGENT_RECORDER_API_KEY"] = "record-only"
        self._isolate_agent_user_environment(env, task.workspace_dir)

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
                target=self._capture_stream,
                args=(process.stdout, stdout_path, agent_config.output_capture_max_bytes, stdout_stats),
                name="agent-stdout-capture",
                daemon=True,
            )
            stderr_thread = threading.Thread(
                target=self._capture_stream,
                args=(process.stderr, stderr_path, agent_config.output_capture_max_bytes, stderr_stats),
                name="agent-stderr-capture",
                daemon=True,
            )
            stdout_thread.start()
            stderr_thread.start()
            try:
                exit_code = process.wait(timeout=agent_config.timeout_seconds)
            except subprocess.TimeoutExpired:
                terminate_process_group(process, signal.SIGTERM)
                try:
                    exit_code = process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    terminate_process_group(process, signal.SIGKILL)
                    exit_code = process.wait(timeout=30)
                    error = f"Local agent harness timed out after {agent_config.timeout_seconds} seconds and required SIGKILL"
                else:
                    error = f"Local agent harness timed out after {agent_config.timeout_seconds} seconds"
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
        return [sys.executable, "-m", "terminal_agent_data_gen.agent.runtime", "--child", str(input_path)]

    def _definition_from_config(self, config: AppConfig) -> "Agent":
        return self.configured(config.agent)

    @staticmethod
    def _isolate_agent_user_environment(env: dict[str, str], workspace_dir: Path) -> None:
        for key in list(env):
            if key == "TERMINAL_AGENT_RECORDER_API_KEY":
                continue
            if SENSITIVE_ENV_NAME_RE.search(key):
                env.pop(key, None)

        home = workspace_dir / ".agent-home"
        user_base = workspace_dir / ".agent-python-userbase"
        cache = workspace_dir / ".agent-cache"
        tmp = workspace_dir / ".agent-tmp"
        for path in (home, user_base, cache, tmp):
            path.mkdir(parents=True, exist_ok=True)

        original_home = env.get("HOME")
        original_path = env.get("PATH", "")
        filtered_path_parts = []
        for value in original_path.split(os.pathsep):
            if not value:
                continue
            if original_home and Path(value) == Path(original_home) / ".local" / "bin":
                continue
            if Path(value).name == "bin" and Path(value).parent.name == ".venv":
                continue
            filtered_path_parts.append(value)

        env["HOME"] = str(home)
        env["PYTHONUSERBASE"] = str(user_base)
        env["XDG_CACHE_HOME"] = str(cache)
        env["PIP_CACHE_DIR"] = str(cache / "pip")
        env["UV_CACHE_DIR"] = str(cache / "uv")
        env["TMPDIR"] = str(tmp)
        env["PATH"] = os.pathsep.join([str(user_base / "bin"), str(home / ".local" / "bin"), *filtered_path_parts])

    @staticmethod
    def _task_payload(task: TaskSpec) -> dict[str, Any]:
        data = task.metadata()
        data["prompt"] = task.prompt
        return data

    @staticmethod
    def _compactor_to_path(compactor: CompactorFunction | None) -> str | None:
        if compactor is None:
            return None
        module = getattr(compactor, "__module__", None)
        name = getattr(compactor, "__name__", None)
        if not module or not name:
            raise TypeError("Agent compactor must be a named function.")
        return f"{module}.{name}"

    @staticmethod
    def _compactor_from_path(path: str | None) -> CompactorFunction | None:
        if not path:
            return None
        module_name, _, name = path.rpartition(".")
        if not module_name or not name:
            raise ValueError(f"Invalid compactor path: {path}")
        compactor = getattr(importlib.import_module(module_name), name)
        if not callable(compactor):
            raise TypeError(f"Compactor is not callable: {path}")
        return compactor

    @staticmethod
    def _set_parameter_description(schema: dict, parameter_path: str, description: str) -> None:
        parts = [part.removesuffix("[]") for part in parameter_path.split(".") if part]
        node = schema
        for part in parts:
            if node.get("type") == "array" and isinstance(node.get("items"), dict):
                node = node["items"]
            properties = node.get("properties") if isinstance(node, dict) else None
            if not isinstance(properties, dict) or part not in properties:
                return
            node = properties[part]
        if isinstance(node, dict):
            node["description"] = description

    @staticmethod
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

    @staticmethod
    def _repo_root() -> Path:
        return Path(__file__).resolve().parents[2]

    @staticmethod
    def _git_commit(path: Path | None) -> str | None:
        if path is None:
            return None
        try:
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=Agent._repo_root(),
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                check=True,
            )
        except Exception:
            return None
        return result.stdout.strip() or None

    @staticmethod
    def _git_dirty(path: Path | None) -> bool | None:
        if path is None:
            return None
        try:
            rel_path = path.relative_to(Agent._repo_root())
        except ValueError:
            return None
        try:
            result = subprocess.run(
                ["git", "status", "--porcelain", "--", str(rel_path)],
                cwd=Agent._repo_root(),
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                check=True,
            )
        except Exception:
            return None
        return bool(result.stdout.strip())

    @staticmethod
    def _content_sha256(path: Path | None) -> str | None:
        if path is None or not path.exists():
            return None
        return hashlib.sha256(path.read_bytes()).hexdigest()
