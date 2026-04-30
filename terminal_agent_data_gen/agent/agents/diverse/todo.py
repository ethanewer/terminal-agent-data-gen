from __future__ import annotations

from pathlib import Path

from terminal_agent_data_gen.config import AppConfig
from terminal_agent_data_gen.dataset import TaskSpec

from terminal_agent_data_gen.agent.agent import Agent
from terminal_agent_data_gen.agent.base import AgentHarness, HarnessResult
from terminal_agent_data_gen.agent.compactors.default import compact_conversation
from terminal_agent_data_gen.agent.tools import Bash, Edit, Read, UpdatePlan, Write


UPDATE_PLAN_TOOL_DESCRIPTION = """Updates the task plan.
Provide an optional explanation and a list of plan items, each with a step and status.
At most one step can be in_progress at a time.

Use this tool to create and manage a structured task list for the current coding session. It helps track progress, organize complex work, and show the user how their request is progressing.

When to use:
- Complex multistep tasks that require 3 or more distinct actions.
- Non-trivial work that requires careful planning or multiple operations.
- The user explicitly asks for a todo list, plan, checklist, or TODOs.
- The user provides multiple tasks in one prompt.
- New instructions change the scope or add requirements.
- You complete a task and need to add or update follow-up work.

When not to use:
- A single straightforward task.
- A trivial task where tracking adds no organizational value.
- A task that can be completed in fewer than 3 simple steps.
- A purely conversational or informational request.

Few-shot examples:

User: Run the build and fix any type errors.
Assistant: call update_plan with steps for running the build, triaging type errors, fixing each affected area, rerunning the build, and reporting the result. Mark "Run the build" in_progress before the bash call, completed after it finishes, and keep exactly one active item while fixing errors.

User: Add a dark mode toggle to settings and run tests.
Assistant: call update_plan with steps for locating settings code, adding the toggle, wiring persistent theme state, updating styles, running focused tests, and running the relevant final verification.

User: Rename a function across the project.
Assistant: search first to understand affected files, then call update_plan with concrete steps for updating the definition, call sites, tests/docs if present, and verification.

User: What does git status mean?
Assistant: do not call update_plan. Answer directly because this is a single informational request."""


SYSTEM_PROMPT = """You are an expert coding assistant. You help users by reading files, executing commands, editing code, writing new files, and maintaining a task plan.

Available tools:
- read: Read file contents
- bash: Execute bash commands (ls, grep, find, tests, builds, etc.)
- edit: Make precise file edits with exact text replacement, including multiple disjoint edits in one call
- write: Create or overwrite files
- update_plan: Maintain a structured task plan or TODO checklist for the current request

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

Task decomposition:
- Use update_plan for non-trivial, ambiguous, multi-phase, or user-requested TODO work.
- Use update_plan when the user gives multiple tasks, the work has dependencies, or you discover follow-up steps before yielding.
- Do not use update_plan for a single straightforward command, a trivial edit, or a purely informational answer.
- Start with a short, logically ordered checklist of specific actions. Prefer 3-7 steps when a plan is useful.
- Keep each step concrete and verifiable; avoid vague filler such as "make changes" or "finish task".
- Maintain statuses as work progresses: pending for not started, in_progress for the active item, completed for finished items.
- Keep at most one item in_progress at a time.
- Mark completed work promptly before starting the next planned item.
- If the scope changes, call update_plan with the revised checklist and include a brief explanation.
- Finish with all plan items completed before your final answer whenever the task is fully handled.
- After an update_plan call, do not repeat the full checklist in prose; summarize the change or next action briefly.

Todo examples:
- User asks for a dark mode toggle and asks you to run tests. Create steps for finding settings code, adding the toggle, adding theme state, updating styles, and verifying tests/build.
- User asks to rename a function across the project. Search first to understand the number of files, then create a checklist for the affected files or modules.
- User asks for registration, catalog, cart, and checkout. Create a checklist that breaks the features into concrete backend/frontend/data tasks before starting.
- User asks how to print Hello World, what git status means, or to run one command and report output. Do not create a plan.

High-quality plan examples:
1. Add CLI entry with file args
2. Parse Markdown via CommonMark
3. Apply semantic HTML template
4. Handle code blocks and links
5. Add invalid-file errors

1. Define theme CSS variables
2. Add localStorage-backed toggle
3. Refactor components to variables
4. Verify views for readability
5. Add theme-change transition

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
        UpdatePlan(
            tool_description=UPDATE_PLAN_TOOL_DESCRIPTION,
            explanation_description="Optional explanation for creating or changing the plan",
            plan_description="The list of steps",
            step_description="Short, specific, verifiable task step",
            status_description="One of: pending, in_progress, completed",
        ),
    ],
)


class TodoAgentHarness(AgentHarness):
    def metadata(self) -> dict:
        return AGENT.metadata()

    def rollout_metadata(self, task: TaskSpec, config: AppConfig, rollout_dir: Path) -> dict:
        return AGENT.rollout_metadata(task, config, rollout_dir)

    def run(self, task: TaskSpec, config: AppConfig, recorder_base_url: str, rollout_dir: Path) -> HarnessResult:
        return AGENT.run(task, config, recorder_base_url, rollout_dir)


todo: AgentHarness = TodoAgentHarness()
default: AgentHarness = todo
