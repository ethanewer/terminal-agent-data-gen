from __future__ import annotations

from pathlib import Path

from terminal_agent_data_gen.config import AppConfig
from terminal_agent_data_gen.dataset import TaskSpec

from terminal_agent_data_gen.agent.agent import Agent
from terminal_agent_data_gen.agent.base import AgentHarness, HarnessResult
from terminal_agent_data_gen.agent.compactors.default import compact_conversation
from terminal_agent_data_gen.agent.tools import Bash, Edit, Read, Write


SYSTEM_PROMPT = """You are an expert coding assistant. You help users by reading files, executing commands, editing code, and writing new files.

Available tools:
- read: Read file contents
- bash: Execute bash commands (ls, grep, find, etc.)
- edit: Make precise file edits with exact text replacement, including multiple disjoint edits in one call
- write: Create or overwrite files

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
        Read(
            tool_description=(
                "Read the contents of a file. Supports text files and images (jpg, png, gif, webp). "
                "Images are sent as attachments. For text files, output is truncated to 2000 lines or "
                "50KB (whichever is hit first). Use offset/limit for large files. When you need the "
                "full file, continue with offset until complete."
            ),
            path_description="Path to the file to read. Relative paths are resolved inside the workspace; absolute paths must also stay inside the workspace.",
            offset_description="Line number to start reading from (1-indexed)",
            limit_description="Maximum number of lines to read",
        ),
        Bash(
            tool_description=(
                "Execute a bash command in the current working directory. Returns stdout and stderr. "
                "Output is truncated to last 2000 lines or 50KB (whichever is hit first). If truncated, "
                "full output is saved to a temp file. Optionally provide a timeout in seconds."
            ),
            command_description="Bash command to execute",
            timeout_description="Timeout in seconds (optional, no default timeout)",
        ),
        Edit(
            tool_description=(
                "Edit a single file using exact text replacement. Every edits[].oldText must match a unique, "
                "non-overlapping region of the original file. If two changes affect the same block or nearby "
                "lines, merge them into one edit instead of emitting overlapping edits. Do not include large "
                "unchanged regions just to connect distant changes."
            ),
            path_description="Path to the file to edit. Relative paths are resolved inside the workspace; absolute paths must also stay inside the workspace.",
            edits_description=(
                "One or more targeted replacements. Each edit is matched against the original file, not "
                "incrementally. Do not include overlapping or nested edits. If two changes touch the same "
                "block or nearby lines, merge them into one edit instead."
            ),
            old_text_description=(
                "Exact text for one targeted replacement. It must be unique in the original file "
                "and must not overlap with any other edits[].oldText in the same call."
            ),
            new_text_description="Replacement text for this targeted edit.",
        ),
        Write(
            tool_description="Write content to a file. Creates the file if it doesn't exist, overwrites if it does. Automatically creates parent directories.",
            path_description="Path to the file to write. Relative paths are resolved inside the workspace; absolute paths must also stay inside the workspace.",
            content_description="Content to write to the file",
        ),
    ],
)


class DefaultAgentHarness(AgentHarness):
    def metadata(self) -> dict:
        return AGENT.metadata()

    def rollout_metadata(self, task: TaskSpec, config: AppConfig, rollout_dir: Path) -> dict:
        return AGENT.rollout_metadata(task, config, rollout_dir)

    def run(self, task: TaskSpec, config: AppConfig, recorder_base_url: str, rollout_dir: Path) -> HarnessResult:
        return AGENT.run(task, config, recorder_base_url, rollout_dir)


default: AgentHarness = DefaultAgentHarness()
