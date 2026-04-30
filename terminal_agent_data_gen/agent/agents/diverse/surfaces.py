from __future__ import annotations

from collections.abc import Callable

from terminal_agent_data_gen.agent.agent import Agent
from terminal_agent_data_gen.agent.compactors.codex import compact_conversation as codex_compact
from terminal_agent_data_gen.agent.compactors.default import compact_conversation as default_compact
from terminal_agent_data_gen.agent.compactors.opencode import compact_conversation as opencode_compact
from terminal_agent_data_gen.agent.compactors.terminus_2 import compact_conversation as terminus_2_compact
from terminal_agent_data_gen.agent.tools import (
    ApplyPatch,
    Bash,
    Edit,
    Find,
    Grep,
    Ls,
    Read,
    Replace,
    ShellDir,
    Tool,
    UpdatePlan,
    Write,
)


PLAN_DESCRIPTION = """Maintain a concise task plan.
Use it for multi-step work, ambiguous changes, or when the request explicitly asks for planning.
Keep at most one item in_progress and update statuses as work progresses."""


def read_tool(tool_name: str = "read") -> Tool:
    return Read(
        tool_name=tool_name,
        tool_description="Read a text or image file from the workspace with truncation for large text files.",
        path_description="Workspace-relative or absolute path to read.",
        offset_description="Optional 1-indexed starting line for large files.",
        limit_description="Optional maximum number of lines to return.",
    )


def bash_tool(tool_name: str = "bash") -> Tool:
    return Bash(
        tool_name=tool_name,
        tool_description="Run a bash command in the current workspace and return combined stdout/stderr.",
        command_description="Exact bash command to execute.",
        timeout_description="Optional timeout in seconds.",
    )


def shell_dir_tool(tool_name: str = "run_shell_command") -> Tool:
    return ShellDir(
        tool_name=tool_name,
        tool_description="Run a shell command, optionally from a workspace-relative directory.",
        command_description="Exact shell command to execute.",
        description_description="Brief reason for running the command.",
        directory_description="Workspace-relative directory to run from. Defaults to the workspace root.",
        timeout_description="Optional timeout in seconds.",
    )


def edit_tool(tool_name: str = "edit") -> Tool:
    return Edit(
        tool_name=tool_name,
        tool_description="Perform exact text replacements in one file. Each oldText must match a unique region.",
        path_description="Workspace-relative or absolute file path to edit.",
        edits_description="One or more exact replacements against the original file content.",
        old_text_description="Exact existing text to replace.",
        new_text_description="Replacement text.",
    )


def replace_tool(tool_name: str = "replace") -> Tool:
    return Replace(
        tool_name=tool_name,
        tool_description="Replace an exact literal string in a file, or create a file when old_string is empty.",
        file_path_description="Workspace-relative or absolute file path.",
        old_string_description="Exact literal text to replace. Use an empty string only to create a new file.",
        new_string_description="Replacement or new file content.",
        expected_replacements_description="Number of occurrences expected. Defaults to 1.",
    )


def write_tool(tool_name: str = "write") -> Tool:
    return Write(
        tool_name=tool_name,
        tool_description="Create or overwrite a file, creating parent directories as needed.",
        path_description="Workspace-relative or absolute file path to write.",
        content_description="Complete file content.",
    )


def grep_tool(tool_name: str = "grep") -> Tool:
    return Grep(
        tool_name=tool_name,
        tool_description="Search workspace files for matching text or regex patterns.",
        pattern_description="Pattern to search for.",
        path_description="Optional path to search within.",
        glob_description="Optional file glob filter.",
        ignore_case_description="Whether to ignore case.",
        literal_description="Treat the pattern as a literal string instead of regex.",
        context_description="Number of context lines to include.",
        limit_description="Maximum number of matches.",
    )


def find_tool(tool_name: str = "find") -> Tool:
    return Find(
        tool_name=tool_name,
        tool_description="Find files or directories by name pattern under the workspace.",
        pattern_description="Filename pattern or glob-like fragment.",
        path_description="Optional directory to search.",
        limit_description="Maximum number of matches.",
    )


def ls_tool(tool_name: str = "ls") -> Tool:
    return Ls(
        tool_name=tool_name,
        tool_description="List files and directories in a workspace path.",
        path_description="Optional directory to list.",
        limit_description="Maximum entries to return.",
    )


def plan_tool(tool_name: str = "update_plan") -> Tool:
    return UpdatePlan(
        tool_name=tool_name,
        tool_description=PLAN_DESCRIPTION,
        explanation_description="Optional note explaining the plan update.",
        plan_description="Ordered list of plan items.",
        step_description="Short, concrete task step.",
        status_description="One of: pending, in_progress, completed.",
    )


def patch_tool(tool_name: str = "apply_patch") -> Tool:
    return ApplyPatch(
        tool_name=tool_name,
        tool_description="Apply a file patch using Begin Patch / Add File / Update File / Delete File sections.",
        patch_description="Complete patch text beginning with *** Begin Patch and ending with *** End Patch.",
    )


def prompt(title: str, body: str) -> str:
    return f"""{title}

{body}

General operating rules:
- Work inside the current workspace unless the task explicitly says otherwise.
- Inspect before changing files.
- Prefer small, reversible edits and run relevant checks when feasible.
- Do not ask for user help unless the task is blocked by missing information.
- Keep final answers concise and mention changed files and verification.

Current working directory: {{cwd}}"""


def codex_prompt(flavor: str) -> str:
    return prompt(
        "You are a Codex-style terminal coding agent.",
        f"""Flavor: {flavor}.
Use repository instructions when present, keep a visible plan for non-trivial work, and prefer patch-style edits for code changes.
Use shell commands for inspection and verification. Avoid destructive commands unless the user asks for them.""",
    )


def opencode_prompt(flavor: str) -> str:
    return prompt(
        "You are an opencode-style model-agnostic terminal agent.",
        f"""Flavor: {flavor}.
Treat permissions and working-directory boundaries as first-class constraints. Prefer targeted file tools for edits, shell for builds/tests, and concise status updates.""",
    )


def gemini_prompt(flavor: str) -> str:
    return prompt(
        "You are a Gemini-CLI-style terminal agent.",
        f"""Flavor: {flavor}.
Use broad context gathering first, directory-aware shell commands when useful, and exact replace/write tools for file changes. Keep commands purposeful and described.""",
    )


def qwen_prompt(flavor: str) -> str:
    return prompt(
        "You are a Qwen-Code-style terminal agent.",
        f"""Flavor: {flavor}.
Use Gemini-like command and file operations, but optimize for compact reasoning, code search, and skill-like task decomposition when work is multi-phase.""",
    )


def claude_prompt(flavor: str) -> str:
    return prompt(
        "You are a Claude-Code-style terminal coding agent.",
        f"""Flavor: {flavor}.
Be conservative with writes, use planning before broad changes, preserve user work, and verify behavior before completion.""",
    )


def generic_prompt(flavor: str) -> str:
    return prompt(
        "You are a generic terminal agent.",
        f"""Flavor: {flavor}.
The tool surface is intentionally generic so training data transfers across terminal harnesses with different tool names and capabilities.""",
    )


GEMINI_TOOLS = [
    shell_dir_tool,
    lambda: read_tool("read_file"),
    lambda: write_tool("write_file"),
    replace_tool,
    lambda: ls_tool("list_directory"),
    lambda: grep_tool("search_file_content"),
    lambda: find_tool("glob"),
]


def _tools(*builders: Callable[[], Tool]) -> list[Tool]:
    return [builder() for builder in builders]


def _semantic_full() -> list[Tool]:
    return _tools(read_tool, bash_tool, edit_tool, write_tool, ls_tool, grep_tool, find_tool, plan_tool)


def _codex_full() -> list[Tool]:
    return _tools(read_tool, bash_tool, patch_tool, edit_tool, write_tool, grep_tool, find_tool, plan_tool)


def _opencode_full() -> list[Tool]:
    return _tools(shell_dir_tool, read_tool, replace_tool, write_tool, ls_tool, grep_tool, find_tool, plan_tool)


def _gemini_full() -> list[Tool]:
    return _tools(*GEMINI_TOOLS, plan_tool)


def _qwen_full() -> list[Tool]:
    return _tools(*GEMINI_TOOLS, lambda: plan_tool("todo_write"))


VARIANTS: dict[str, tuple[Callable[[str], str], str, Callable[[], list[Tool]], Callable]] = {
    "codex_full": (codex_prompt, "full semantic tools plus apply_patch and plan", _codex_full, codex_compact),
    "codex_slim": (codex_prompt, "slim shell plus apply_patch", lambda: _tools(bash_tool, patch_tool), codex_compact),
    "codex_plan": (codex_prompt, "shell, read, apply_patch, and explicit planning", lambda: _tools(read_tool, bash_tool, patch_tool, plan_tool), codex_compact),
    "codex_search_patch": (codex_prompt, "search-first patch workflow", lambda: _tools(read_tool, grep_tool, find_tool, patch_tool), codex_compact),
    "openai_shell": (codex_prompt, "OpenAI Responses-style shell-only loop", lambda: _tools(lambda: shell_dir_tool("shell")), codex_compact),
    "opencode_full": (opencode_prompt, "permission-oriented shell and file tools", _opencode_full, opencode_compact),
    "opencode_slim": (opencode_prompt, "slim shell, search, and exact replace", lambda: _tools(shell_dir_tool, grep_tool, replace_tool), opencode_compact),
    "opencode_permissions": (opencode_prompt, "permission-aware planning with directory shell", lambda: _tools(shell_dir_tool, read_tool, replace_tool, plan_tool), opencode_compact),
    "gemini_full": (gemini_prompt, "Gemini CLI-style names and directory-aware shell", _gemini_full, default_compact),
    "gemini_slim": (gemini_prompt, "slim run_shell_command, read_file, replace", lambda: _tools(shell_dir_tool, lambda: read_tool("read_file"), replace_tool), default_compact),
    "gemini_plan": (gemini_prompt, "plan mode with shell and read-only discovery", lambda: _tools(shell_dir_tool, lambda: read_tool("read_file"), lambda: ls_tool("list_directory"), plan_tool), default_compact),
    "gemini_yolo": (gemini_prompt, "autonomous shell-heavy surface with write and replace", lambda: _tools(shell_dir_tool, replace_tool, lambda: write_tool("write_file")), default_compact),
    "qwen_full": (qwen_prompt, "Qwen Code full Gemini-derived tool surface", _qwen_full, opencode_compact),
    "qwen_slim": (qwen_prompt, "Qwen slim command and replace surface", lambda: _tools(shell_dir_tool, replace_tool, lambda: write_tool("write_file")), opencode_compact),
    "qwen_skills": (qwen_prompt, "skill-like decomposition with search and plan", lambda: _tools(shell_dir_tool, lambda: read_tool("read_file"), lambda: grep_tool("search_file_content"), lambda: plan_tool("todo_write")), opencode_compact),
    "claude_code_full": (claude_prompt, "conservative full coding surface", _semantic_full, opencode_compact),
    "claude_code_slim": (claude_prompt, "read, bash, edit only", lambda: _tools(read_tool, bash_tool, edit_tool), opencode_compact),
    "hybrid_codex_gemini": (generic_prompt, "Codex apply_patch with Gemini directory shell", lambda: _tools(shell_dir_tool, patch_tool, replace_tool, grep_tool, plan_tool), codex_compact),
    "hybrid_qwen_opencode": (generic_prompt, "Qwen/Gemini tools with opencode-style anchored memory", lambda: _tools(shell_dir_tool, lambda: read_tool("read_file"), replace_tool, lambda: grep_tool("search_file_content"), lambda: plan_tool("todo_write")), opencode_compact),
    "hybrid_claude_codex": (generic_prompt, "conservative planning with patch edits", lambda: _tools(read_tool, bash_tool, patch_tool, edit_tool, plan_tool), terminus_2_compact),
    "generic_full": (generic_prompt, "maximal generic semantic surface", _semantic_full, default_compact),
    "generic_slim": (generic_prompt, "portable read and bash baseline", lambda: _tools(read_tool, bash_tool), default_compact),
    "search_edit": (generic_prompt, "search and exact edit without shell", lambda: _tools(ls_tool, grep_tool, find_tool, read_tool, edit_tool), default_compact),
    "file_ops_only": (generic_prompt, "filesystem-only read/write/edit/list surface", lambda: _tools(read_tool, write_tool, edit_tool, ls_tool, find_tool), default_compact),
    "shell_plan": (generic_prompt, "bash-only with explicit plan tracking", lambda: _tools(bash_tool, plan_tool), default_compact),
}

VARIANT_NAMES = tuple(sorted(VARIANTS))


def make_agent(name: str, source_path: str) -> Agent:
    try:
        prompt_builder, flavor, tool_builder, compactor = VARIANTS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown diverse agent variant: {name}") from exc
    return Agent(source_path=source_path, system_prompt=prompt_builder(flavor), compactor=compactor, tools=tool_builder())
