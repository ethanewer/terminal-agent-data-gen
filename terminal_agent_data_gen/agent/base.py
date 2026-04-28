from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from terminal_agent_data_gen.config import AppConfig
from terminal_agent_data_gen.dataset import TaskSpec


@dataclass
class HarnessResult:
    status: str
    exit_code: int | None
    started_at: str
    ended_at: str
    duration_ms: int
    command: list[str]
    cwd: str
    stdout_path: str | None = None
    stderr_path: str | None = None
    events_path: str | None = None
    session_dir: str | None = None
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "exit_code": self.exit_code,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "duration_ms": self.duration_ms,
            "command": self.command,
            "cwd": self.cwd,
            "stdout_path": self.stdout_path,
            "stderr_path": self.stderr_path,
            "events_path": self.events_path,
            "session_dir": self.session_dir,
            "error": self.error,
            "extra": self.extra,
        }


class AgentHarness(Protocol):
    def metadata(self) -> dict[str, Any]:
        ...

    def rollout_metadata(self, task: TaskSpec, config: AppConfig, rollout_dir: Path) -> dict[str, Any]:
        ...

    def run(self, task: TaskSpec, config: AppConfig, recorder_base_url: str, rollout_dir: Path) -> HarnessResult:
        ...
