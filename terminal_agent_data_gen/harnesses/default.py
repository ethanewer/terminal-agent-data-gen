from __future__ import annotations

from pathlib import Path

from terminal_agent_data_gen.config import AppConfig
from terminal_agent_data_gen.dataset import TaskSpec

from .agent import Agent, LocalAgentHarness
from .base import AgentHarness, HarnessResult
from .tools import Bash, Edit, Read, Write


SYSTEM_PROMPT = """You are an expert coding assistant operating inside pi, a coding agent harness. You help users by reading files, executing commands, editing code, and writing new files.

Available tools:
{tools_list}

In addition to the tools above, you may have access to other custom tools depending on the project.

Guidelines:
{guidelines}

Pi documentation (read only when the user asks about pi itself, its SDK, extensions, themes, or TUI):
- Main documentation: {readme_path}
- Additional docs: {docs_path}
- Examples: {examples_path} (extensions, custom tools, SDK)
- When asked about: extensions (docs/extensions.md, examples/extensions/), themes (docs/themes.md), prompt templates (docs/prompt-templates.md), TUI components (docs/tui.md), keybindings (docs/keybindings.md), SDK integrations (docs/sdk.md), custom providers (docs/custom-provider.md), adding models (docs/models.md), pi packages (docs/packages.md)
- When working on pi topics, read the docs and examples, and follow .md cross-references before implementing
- Always read pi .md files completely and follow links to related docs (e.g., tui.md for TUI API details)"""


agent = Agent(
    name="default-terminal-agent",
    version="0.70.2",
    system_prompt=SYSTEM_PROMPT,
    tools=[
        Read(
            tool_description=(
                "Read the contents of a file. Supports text files and images (jpg, png, gif, webp). "
                "Images are sent as attachments. For text files, output is truncated to 2000 lines or "
                "50KB (whichever is hit first). Use offset/limit for large files. When you need the "
                "full file, continue with offset until complete."
            ),
            path_description="Path to the file to read (relative or absolute)",
            offset_description="Line number to start reading from (1-indexed)",
            limit_description="Maximum number of lines to read",
            prompt_snippet="Read file contents",
            prompt_guidelines=["Use read to examine files instead of cat or sed."],
        ),
        Bash(
            tool_description=(
                "Execute a bash command in the current working directory. Returns stdout and stderr. "
                "Output is truncated to last 2000 lines or 50KB (whichever is hit first). If truncated, "
                "full output is saved to a temp file. Optionally provide a timeout in seconds."
            ),
            command_description="Bash command to execute",
            timeout_description="Timeout in seconds (optional, no default timeout)",
            prompt_snippet="Execute bash commands (ls, grep, find, etc.)",
        ),
        Edit(
            tool_description=(
                "Edit a single file using exact text replacement. Every edits[].oldText must match a unique, "
                "non-overlapping region of the original file. If two changes affect the same block or nearby "
                "lines, merge them into one edit instead of emitting overlapping edits. Do not include large "
                "unchanged regions just to connect distant changes."
            ),
            path_description="Path to the file to edit (relative or absolute)",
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
            prompt_snippet="Make precise file edits with exact text replacement, including multiple disjoint edits in one call",
            prompt_guidelines=[
                "Use edit for precise changes (edits[].oldText must match exactly)",
                "When changing multiple separate locations in one file, use one edit call with multiple entries in edits[] instead of multiple edit calls",
                "Each edits[].oldText is matched against the original file, not after earlier edits are applied. Do not emit overlapping or nested edits. Merge nearby changes into one edit.",
                "Keep edits[].oldText as small as possible while still being unique in the file. Do not pad with large unchanged regions.",
            ],
        ),
        Write(
            tool_description="Write content to a file. Creates the file if it doesn't exist, overwrites if it does. Automatically creates parent directories.",
            path_description="Path to the file to write (relative or absolute)",
            content_description="Content to write to the file",
            prompt_snippet="Create or overwrite files",
            prompt_guidelines=["Use write only for new files or complete rewrites."],
        ),
    ],
)


class DefaultAgentHarness(LocalAgentHarness, AgentHarness):
    def __init__(self) -> None:
        super().__init__(agent)

    def run(self, task: TaskSpec, config: AppConfig, recorder_base_url: str, rollout_dir: Path) -> HarnessResult:
        return super().run(task, config, recorder_base_url, rollout_dir)


default: AgentHarness = DefaultAgentHarness()
