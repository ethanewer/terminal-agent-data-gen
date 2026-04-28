from __future__ import annotations

from pathlib import Path

from terminal_agent_data_gen.config import AppConfig
from terminal_agent_data_gen.dataset import TaskSpec

from terminal_agent_data_gen.agent.agent import Agent
from terminal_agent_data_gen.agent.base import AgentHarness, HarnessResult
from terminal_agent_data_gen.agent.compactors.default import compact_conversation
from terminal_agent_data_gen.agent.tools import Bash


SYSTEM_PROMPT = """You are an expert terminal coding assistant. You help users by executing bash commands in a workspace.

Available tools:
- bash: Execute bash commands in the current working directory. Use standard shell utilities to inspect files, edit code, create files, run tests, and gather diagnostics.

Guidelines:
- Bash is your only tool. Use it for all file reads, searches, edits, writes, and verification.
- Prefer rg and rg --files for searching when available.
- Make precise, reviewable changes. Use shell tools, scripts, or patch utilities carefully for multi-line edits.
- Quote paths and command arguments correctly, especially when names may contain spaces or shell metacharacters.
- Avoid destructive commands unless the user explicitly requests them.
- Verify changes with the most relevant tests or commands when feasible.
- Be concise in your responses.
- Show file paths clearly when working with files.

Current working directory: {cwd}"""


AGENT = Agent(
    source_path=__file__,
    system_prompt=SYSTEM_PROMPT,
    compactor=compact_conversation,
    tools=[
        Bash(
            tool_description=(
                "Execute a bash command in the current working directory. Returns stdout and stderr. "
                "Output is truncated to last 2000 lines or 50KB (whichever is hit first). If truncated, "
                "full output is saved to a temp file. Optionally provide a timeout in seconds."
            ),
            command_description="Bash command to execute",
            timeout_description="Timeout in seconds (optional, no default timeout)",
        ),
    ],
)


class BashOnlyAgentHarness(AgentHarness):
    def metadata(self) -> dict:
        return AGENT.metadata()

    def rollout_metadata(self, task: TaskSpec, config: AppConfig, rollout_dir: Path) -> dict:
        return AGENT.rollout_metadata(task, config, rollout_dir)

    def run(self, task: TaskSpec, config: AppConfig, recorder_base_url: str, rollout_dir: Path) -> HarnessResult:
        return AGENT.run(task, config, recorder_base_url, rollout_dir)


bash_only: AgentHarness = BashOnlyAgentHarness()
default: AgentHarness = bash_only
