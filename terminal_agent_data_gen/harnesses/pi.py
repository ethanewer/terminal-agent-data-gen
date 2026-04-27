from __future__ import annotations

import os
import signal
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any

from terminal_agent_data_gen.config import AppConfig
from terminal_agent_data_gen.dataset import TaskSpec
from terminal_agent_data_gen.util import monotonic_ms, utc_now, write_json

from .base import HarnessResult


class PiHarness:
    def metadata(self) -> dict[str, Any]:
        return {
            "implementation": "pi-cli",
            "notes": "Uses Pi's built-in provider/model registry with the deepseek provider baseUrl overridden to the recorder proxy.",
        }

    def run(self, task: TaskSpec, config: AppConfig, recorder_base_url: str, rollout_dir: Path) -> HarnessResult:
        agent = config.agent
        pi_agent_dir = rollout_dir / "pi-agent"
        session_dir = rollout_dir / "pi-sessions"
        pi_agent_dir.mkdir(parents=True, exist_ok=True)
        session_dir.mkdir(parents=True, exist_ok=True)
        self._write_models_json(config, recorder_base_url, pi_agent_dir)

        stdout_path = rollout_dir / "pi-events.jsonl"
        stderr_path = rollout_dir / "pi-stderr.txt"
        command = self._build_command(task, config, session_dir)
        env = os.environ.copy()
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
                name="pi-stdout-capture",
                daemon=True,
            )
            stderr_thread = threading.Thread(
                target=_capture_stream,
                args=(process.stderr, stderr_path, agent.output_capture_max_bytes, stderr_stats),
                name="pi-stderr-capture",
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
                    error = f"Pi harness timed out after {agent.timeout_seconds} seconds and required SIGKILL"
                else:
                    error = f"Pi harness timed out after {agent.timeout_seconds} seconds"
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
            error = f"Pi exited with code {exit_code}"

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

    def _build_command(self, task: TaskSpec, config: AppConfig, session_dir: Path) -> list[str]:
        agent = config.agent
        model = config.model
        package_spec = f"{agent.package}@{agent.version}" if agent.version else agent.package
        cmd = [*agent.command, package_spec]
        cmd.extend(["--provider", agent.provider])
        cmd.extend(["--model", model.id])
        cmd.extend(["--thinking", model.reasoning_effort if model.thinking_enabled else "off"])
        cmd.extend(["--mode", agent.mode])
        cmd.extend(["--print"])
        cmd.extend(["--session-dir", str(session_dir)])
        if not agent.context_files:
            cmd.append("--no-context-files")
        if not agent.extension_discovery:
            cmd.append("--no-extensions")
        if not agent.skill_discovery:
            cmd.append("--no-skills")
        if not agent.prompt_template_discovery:
            cmd.append("--no-prompt-templates")
        if agent.allowed_tools is not None:
            if agent.allowed_tools:
                cmd.extend(["--tools", ",".join(agent.allowed_tools)])
            else:
                cmd.append("--no-tools")
        if agent.system_prompt:
            cmd.extend(["--system-prompt", agent.system_prompt])
        for prompt in agent.append_system_prompt:
            cmd.extend(["--append-system-prompt", prompt])
        for extension in agent.extensions:
            cmd.extend(["--extension", extension])
        for skill in agent.skills:
            cmd.extend(["--skill", skill])
        for template in agent.prompt_templates:
            cmd.extend(["--prompt-template", template])
        cmd.extend(agent.extra_args)
        cmd.append(task.prompt)
        return cmd


def pi_package_available() -> bool:
    return bool(shutil.which("npx"))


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
