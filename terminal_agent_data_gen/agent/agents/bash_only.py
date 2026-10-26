from __future__ import annotations

from pathlib import Path

from terminal_agent_data_gen.config import AppConfig
from terminal_agent_data_gen.dataset import TaskSpec

from terminal_agent_data_gen.agent.agent import Agent
from terminal_agent_data_gen.agent.base import AgentHarness, HarnessResult
from terminal_agent_data_gen.agent.compactors.default import compact_conversation
from terminal_agent_data_gen.agent.tools import Bash


SYSTEM_PROMPT = """You are an expert coding assistant. You help users by reading files, executing commands, editing code, and writing new files.

Available tools:
- bash: Execute bash commands (ls, grep, find, etc.)

Guidelines:
- Use bash for file operations like ls, rg, find
- Use read to examine files instead of cat or sed.
- Use edit for precise changes (edits[].oldText must match exactly)
- When changing multiple separate locations in one file, use one edit call with multiple entries in edits[] instead of multiple edit calls
- Each edits[].oldText is matched against the original file, not after earlier edits are applied. Do not emit overlapping or nested edits. Merge nearby changes into one edit.
- Keep edits[].oldText as small as possible while still being unique in the file. Do not pad with large unchanged regions.
- Use write only for new files or complete rewrites.
- Be concise in your responses
- Show file paths clearly when working with files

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
