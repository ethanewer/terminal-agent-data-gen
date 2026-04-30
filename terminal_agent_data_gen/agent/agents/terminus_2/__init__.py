from __future__ import annotations

import hashlib
import os
import signal
import subprocess
import sys
import threading
import uuid
from pathlib import Path
from typing import Any

from terminal_agent_data_gen.agent.agent import Agent
from terminal_agent_data_gen.agent.base import AgentHarness, HarnessResult
from terminal_agent_data_gen.agent.tools import terminate_process_group
from terminal_agent_data_gen.config import AppConfig
from terminal_agent_data_gen.dataset import TaskSpec
from terminal_agent_data_gen.util import monotonic_ms, utc_now, write_json

from .prompts import TERMINUS_JSON_TEMPLATE


class Terminus2AgentHarness(AgentHarness):
    """Local Harbor Terminus-2-style mono-tool harness.

    This harness uses a plain JSON prompt and an interactive tmux session instead
    of function tools. It is recorder-compatible because model calls are still
    OpenAI-compatible chat completions through the local proxy.
    """

    def metadata(self) -> dict[str, Any]:
        return {
            "implementation": "local-python-terminus-2",
            "api": "openai-completions",
            "transport": "non-streaming",
            "tool_model": "tmux-keystrokes",
            "source": self._source_metadata(),
            "upstream_reference": {
                "name": "Harbor Terminus-2",
                "url": "https://github.com/harbor-framework/harbor/tree/main/src/harbor/agents/terminus_2",
                "license": "Apache-2.0",
            },
        }

    def rollout_metadata(self, task: TaskSpec, config: AppConfig, rollout_dir: Path) -> dict[str, Any]:
        return {
            "source": self._source_metadata(),
            "parser": "json",
            "prompt_template": TERMINUS_JSON_TEMPLATE,
            "prompt_resolved_preview": TERMINUS_JSON_TEMPLATE.format(
                instruction=task.prompt,
                terminal_state="",
            ),
            "tools_resolved": [],
            "tool_names_resolved": ["tmux_keystrokes"],
            "max_turns": self._max_turns_from_args(config.agent.extra_args),
        }

    def run(self, task: TaskSpec, config: AppConfig, recorder_base_url: str, rollout_dir: Path) -> HarnessResult:
        agent_config_dir = rollout_dir / "agent"
        session_dir = rollout_dir / "sessions"
        agent_config_dir.mkdir(parents=True, exist_ok=True)
        session_dir.mkdir(parents=True, exist_ok=True)
        session_name = f"terminus-2-{uuid.uuid4().hex[:12]}"
        input_path = rollout_dir / "terminus-2-input.json"
        write_json(
            input_path,
            {
                "config": config.to_dict(),
                "task": self._task_payload(task),
                "recorder_base_url": recorder_base_url,
                "rollout_dir": str(rollout_dir),
                "session_dir": str(session_dir),
                "session_name": session_name,
            },
        )

        stdout_path = rollout_dir / "agent-events.jsonl"
        stderr_path = rollout_dir / "agent-stderr.txt"
        command = [sys.executable, "-m", "terminal_agent_data_gen.agent.agents.terminus_2.runtime", "--child", str(input_path)]
        env = os.environ.copy()
        repo_root = str(Path(__file__).resolve().parents[4])
        env["PYTHONPATH"] = repo_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["TERMINAL_AGENT_OUTPUT_DIR"] = str(rollout_dir / "artifacts")
        env["TERMINAL_AGENT_RECORDER_API_KEY"] = "record-only"
        Agent._isolate_agent_user_environment(env, task.workspace_dir)
        started_at = utc_now()
        start_ms = monotonic_ms()
        status = "success"
        exit_code = None
        error = None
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
                target=Agent._capture_stream,
                args=(process.stdout, stdout_path, config.agent.output_capture_max_bytes, stdout_stats),
                daemon=True,
            )
            stderr_thread = threading.Thread(
                target=Agent._capture_stream,
                args=(process.stderr, stderr_path, config.agent.output_capture_max_bytes, stderr_stats),
                daemon=True,
            )
            stdout_thread.start()
            stderr_thread.start()
            try:
                exit_code = process.wait(timeout=config.agent.timeout_seconds)
            except subprocess.TimeoutExpired:
                terminate_process_group(process, signal.SIGTERM)
                try:
                    exit_code = process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    terminate_process_group(process, signal.SIGKILL)
                    exit_code = process.wait(timeout=30)
                finally:
                    self._kill_tmux_session(session_name)
                status = "timeout"
                error = f"Terminus-2 harness timed out after {config.agent.timeout_seconds} seconds"
            finally:
                stdout_thread.join(timeout=30)
                stderr_thread.join(timeout=30)
        except Exception as exc:
            status = "error"
            error = repr(exc)
        if status == "success" and exit_code != 0:
            status = "error"
            error = f"Terminus-2 harness exited with code {exit_code}"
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
                "child_input": str(input_path),
                "agent_config_dir": str(agent_config_dir),
                "stdout_capture": stdout_stats,
                "stderr_capture": stderr_stats,
                "tmux_pane_log": str(rollout_dir / "terminus_2.pane"),
                "tmux_session_name": session_name,
            },
        )

    @staticmethod
    def _max_turns_from_args(args: list[str]) -> int:
        if "--max-turns" in args:
            index = args.index("--max-turns")
            if index + 1 < len(args):
                return max(1, int(args[index + 1]))
        return 1_000_000

    @staticmethod
    def _task_payload(task: TaskSpec) -> dict[str, Any]:
        data = task.metadata()
        data["prompt"] = task.prompt
        return data

    @staticmethod
    def _source_metadata() -> dict[str, Any]:
        paths = [
            Path(__file__).resolve(),
            Path(__file__).with_name("runtime.py").resolve(),
            Path(__file__).with_name("prompts.py").resolve(),
            Path(__file__).with_name("terminus_json_plain_parser.py").resolve(),
        ]
        digest = hashlib.sha256()
        files = []
        for path in paths:
            data = path.read_bytes()
            digest.update(path.name.encode("utf-8"))
            digest.update(b"\0")
            digest.update(data)
            files.append(
                {
                    "path": str(path),
                    "git_dirty": Agent._git_dirty(path),
                    "content_sha256": hashlib.sha256(data).hexdigest(),
                }
            )
        primary = paths[0]
        return {
            "path": str(primary),
            "git_commit": Agent._git_commit(primary),
            "git_dirty": any(file["git_dirty"] for file in files),
            "content_sha256": digest.hexdigest(),
            "files": files,
        }

    @staticmethod
    def _kill_tmux_session(session_name: str) -> None:
        subprocess.run(["tmux", "kill-session", "-t", session_name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


default: AgentHarness = Terminus2AgentHarness()
